# Lecture digest: CMU 16-831 L13 "Optimal Control" (Spring 2024, instructor Guanya Shi, LeCAR Lab)

Source: `/data/dust/user/oezkanay/src/ethz-course-2026/sim/materials/Lecture_13-Optimal_Control.pdf` (40 slides; slide 40 is "Thank You").
Position in the course: Topic group 5 "Model-based RL", Part 2 "how can we make decisions if we *know* the dynamics". L12 covered control-theory basics (Lyapunov, robust/adaptive control, continuous-time LQR, linearization); the lecture after this one covers *unknown* dynamics (model learning, Dreamer, MBRL+MFRL).

How this digest was produced. All 40 slides were read as page images. Equations were transcribed from the slides and, where the rendering was ambiguous, reconstructed from standard references (Bertsekas; Tassa/Erez/Todorov 2012 for iLQR/DDP; Williams et al. 2017 for MPPI; Boyd EE364b for SCP). Every reconstructed formula is marked "[reconstructed]". The general LQR recursion (Section 3.6), the DARE fixed point, and the MPPI weights were verified numerically with a numpy/torch script (Riccati optimal cost = V_1(x_1) = direct Newton solution to 1e-15); the script is in the session scratchpad (`verify_lqr.py`) and depends only on numpy + torch.

Relation to the ETH course repo: hw2 (PID, IK, Jacobian, PPO on the SO-101 arm in MuJoCo), hw3 (teleop, zarr datasets, action chunking, DAgger, goal-conditioned multitask BC) and hw4 (value/policy iteration, DQN, PPO, SAC) contain no MPC/LQR/CEM/MPPI material, so this lecture is the only place in the material set that covers model-based optimal control. The interview simulation should therefore treat this lecture as the "classical control" counterpart to the learned-policy material.

---

## 1. Outline of the deck

| Slides | Block | Content |
|---|---|---|
| 1-4 | Framing | Title (continuous `xdot = f(x,u)` vs discrete `x_{t+1} = f(x_t,u_t)`), course structure, outline of the MBRL topic group (Part 1 control basics, Part 2 known dynamics = this lecture, Part 3 unknown dynamics = next lecture). |
| 5-7 | Problem statement | Recap of control goals; "MBRL and optimal control are essentially both solving" the finite-horizon constrained trajectory-optimization (TO) problem; open-loop TO (planning) vs closed-loop policy optimization; "MBRL is basically optimal control with an unknown model". |
| 8-10 | Worked examples | Minimum-control-energy TO with obstacle: double integrator (converges in ~4 SCP iterations) vs unicycle (~12 iterations). "Dynamics matters!" |
| 11-12 | MPC | Receding-horizon formulation with terminal cost-to-go `V_t(x_{t+H})`; execute only `u*_{t|t}`; implicitly closed loop; better `V_t` allows shorter `H`. |
| 13-14 | Solver taxonomy + QP | Convex -> QP (OSQP, Gurobi); QP without state/action constraints -> LQR; nonconvex -> SQP/SCP (local), iLQR/DDP (DP + local), sampling (MPPI, CEM, CMA-ES). QP cost grows cubically in `T` and in `dim([x;u])`. |
| 15-19 | LQR | Notation `C_t = [[Q_t,N_t],[N_t^T,R_t]]`, `l_t`, `F_t=[A_t B_t]`, `g_t`; warm-up standard LQR: quadratic value function ansatz, Bellman recursion, Riccati backward pass, gain `K_t`, `u_t = -K_t x_t`; time-invariant case and DARE; stabilizability -> `rho(A-BK) < 1`. |
| 20 | Stochastic LQR | Additive zero-mean i.i.d. noise leaves the policy unchanged; only adds `q_t = q_{t+1} + 1/2 Tr(W P_{t+1})` to the value. |
| 21-24 | General LQR | Affine dynamics, cross term `N_t`, linear terms `l_t`: `V_t = 1/2 x^T P_t x + x^T r_t + q_t`; full backward recursion with `S_t, K_t, k_t, P_t, r_t, q_t`; `u_t = -K_t x_t - k_t`; "complexity cubic in dim but linear in T; cannot easily handle constraints". |
| 25-30 | SQP / SCP | Affinize dynamics and constraints around the current trajectory (not around a fixed equilibrium), quadratic cost approximation, trust region `||z - z^(i)|| <= eps`, iterate; initialization (shift previous MPC solution, heuristic, RRT-style search, learning); Neural-Swarm2 example (AO-RRT init + SCP); SCP in Boyd's generality; "a heuristic that can fail, depends on initialization, often works very well in practice". |
| 31-34 | iLQR / DDP | Same linear-quadratic approximation, but solved by one Riccati backward pass + one forward simulation with the *real nonlinear dynamics*; feedback structure `u = -K x - k` makes it fast and robust; constraints via penalties / augmented Lagrangian; connection to Newton's method (GD = Newton with `H = I/eta`); DDP = full second-order (keeps `nabla^2 f_t`); complexity linear in horizon. |
| 35-39 | Sampling-based TO/MPC | Generic loop (sample N sequences, roll out, weight, update distribution); MPPI (softmax weights with temperature `lambda`), CEM (top-K elites), CMA-ES / DMD-MPC (smoothed mean/covariance updates with learning rates); receding horizon by shifting `mu_t, Sigma_t`; "8192 samples, H = 40, ~80 Hz on a laptop GTX 1660 Ti"; Crazyflie 2.1 under wind; MPPI pseudo-code from Williams et al. |
| 40 | End | — |

---

## 2. Key ideas slide-by-slide (condensed)

- **S1 (title).** Two equivalent dynamics views: continuous `xdot = dx/dt = f(x,u)` and discrete `x_{t+1} = f(x_t,u_t)`. Motivating pictures: quadrotor aerodynamics in wind (Neural-Fly), fluid dynamics (MIT van Rees lab), off-road vehicle (UW Racer team). Message: real robot dynamics are hard, and everything in this lecture assumes we have *some* model `f`.
- **S3-S4 (course/outline).** This is the one lecture in the MBRL topic group on *known* dynamics: TO and MPC, discrete-time LQR, SQP/SCP, iLQR/DDP, sampling-based MPC.
- **S5 (recap).** Given `f`, design a *feedback* policy `u = pi(x)` for: stabilization to `x_d`, tracking `x_d(t)`, **minimizing a cost function ("it is where RL started!")**, adaptivity to uncertainty, robustness to disturbance. Control theory rigorously defines and analyzes these goals.
- **S6 (MBRL = optimal control).** The shared problem: `min_{x,u} sum_{t=1}^T c_t(x_t,u_t)` s.t. `x_{t+1} = f_t(x_t,u_t)`, `x_t in X_t` (e.g. collision avoidance), `u_t in U_t` (actuation limits). Horizon `T` can be fixed and finite, infinite, or a decision variable (then it is a *time-optimal* control problem).
- **S7 (TO vs policy optimization).** Open-loop TO = planning: solve `x_{1:T}, u_{1:T}` and hand it to a low-level feedback controller. Closed-loop policy optimization: find `u = pi(x)`. "MBRL is basically optimal control with an unknown model." Today `f_{1:T}` known; next lecture unknown.
- **S8 (double integrator).** `min sum ||u_t||_2^2`, `x_0 = [0,0]`, `x_T = [10,0]`, `x_t` not in a red circle (obstacle at ~(5,0), radius ~1), `u_t in U`. State `[x, y, xdot, ydot]`, `A = [[0,0,1,0],[0,0,0,1],[0,0,0,0],[0,0,0,0]]`, `B = [[0,0],[0,0],[1,0],[0,1]]`. Minimum control energy. **Nonconvexity comes only from the obstacle-exclusion constraint** (dynamics linear, cost convex). Solved by SCP; plot shows initial guess (triangle) then traj 1-4, i.e. ~4 iterations to converge.
- **S9 (unicycle).** Same cost/constraints, but `[xdot, ydot, thetadot] = [u_1 cos(theta), u_1 sin(theta), u_2]` (`u_1` forward speed, `u_2` turn rate). "More" nonconvex: **nonconvexity now from both the obstacle and the nonlinear (bilinear) dynamics.** SCP needs ~12 iterations (plot shows initial semicircle, traj 1, 6, 11, 12).
- **S10 (dynamics matters).** Same task, different dynamics -> different optimal paths and very different solver behavior. Rhetorical question: what happens if we ignore dynamics? (Answer: a geometric path planner produces paths a nonholonomic robot cannot track; tracking error and constraint violations appear at execution.)
- **S11 (MPC).** Solve an `H`-step TO problem (`H << T`) **at every time step** from the measured `x_t`: `min_u sum_{h=0}^{H-1} c_{t+h}(x_{t+h},u_{t+h}) + V_t(x_{t+H})` s.t. dynamics for `h in [0,H-1]`, state constraints for `h in [1,H]`, input constraints for `h in [0,H-1]`. Solution `u*_{t|t}, ..., u*_{t+H-1|t}`. **Key: execute only `u*_{t|t}` and re-solve at `t+1`.**
- **S12 (MPC properties).** Forward-moving horizon = receding-horizon control. Implicitly closed loop because `u*_{t|t}` depends on `x_t`. **The cost-to-go / terminal cost / value function `V_t` is important: a better `V_t` allows a shorter horizon `H`.** `V_t` can come from heuristics, offline data/learning (e.g. a learned value function), or online estimation.
- **S13/S25 (solver taxonomy).** Convex -> QP; QP w/o state/action constraints -> LQR. Nonconvex -> (a) local optimization: SQP/SCP; (b) DP + local optimization: iLQR/DDP; (c) sampling: MPPI, CEM, CMA-ES.
- **S14 (QP-based TO).** General QP form with stage cost `1/2 z_t^T C_t z_t + z_t^T l_t` (`z_t = [x_t;u_t]`), affine dynamics `x_{t+1} = F_t z_t + g_t`, box-type linear constraints `d_t^min <= D_t z_t <= d_t^max`. Solvers: OSQP, Gurobi. **Complexity grows cubically as `T` or `dim(z_t)` increases** (generic dense solve). QP is the basis of most nonconvex TO/MPC algorithms.
- **S15 (LQR).** Linear (affine) dynamics + quadratic cost + **no state/action constraints** -> dynamic programming with an analytic solution. Notation: `C_t = [[Q_t, N_t],[N_t^T, R_t]] > 0` in `R^{(n+m)x(n+m)}`, `l_t = [l_{x,t}; l_{u,t}]`, `F_t = [A_t  B_t]`.
- **S16-S18 (standard LQR warm-up).** `N_t = 0`, `l_t = g_t = 0`. Ansatz `V_t(x) = 1/2 x^T P_t x`; check at `T`: `P_T = Q_T`; Bellman recursion `V_t(x_t) = min_u 1/2 x_t^T Q_t x_t + 1/2 u^T R_t u + V_{t+1}(A_t x_t + B_t u)`; complete the square -> `u* = -K_t x_t`, `P_t` = Riccati recursion. Remarks: total optimal cost `V_1(x_1) = 1/2 x_1^T P_1 x_1`; **LQR returns a linear feedback controller: not only a sequence of actions but a sequence of feedback gains.**
- **S19 (time-invariant, infinite horizon).** For fixed `A,B,Q,R`, `P_T = Q` and the same backward pass; as `T -> inf` solve the DARE `P = Q + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A`, time-invariant gain `K`, policy `u_t = -K x_t`; if `(A,B)` is stabilizable and (slide's wording) `(A^T, Q)` is stabilizable, `u = -Kx` is stabilizing, `rho(A - BK) < 1`. (Standard statement: `(A,B)` stabilizable and `(A, Q^{1/2})` detectable, which is the dual of `(A^T, Q^{1/2})` stabilizable; the slide compresses this.)
- **S20 (stochastic LQR).** `x_{t+1} = A_t x_t + B_t u_t + w_t`, `E[w_t] = 0`, `E[w_t w_t^T] = W`, i.i.d. **Does not change the policy structure** (certainty equivalence). `V_t(x) = 1/2 x^T P_t x + q_t` with `q_T = 0`, `q_t = q_{t+1} + 1/2 Tr(W P_{t+1})`; `P_t, K_t, u_t` unchanged; optimal expected cost `1/2 x_1^T P_1 x_1 + q_1`.
- **S21-S24 (general LQR).** With cross term `N_t`, linear cost terms `l_t`, affine offset `g_t`: `V_t(x) = 1/2 x^T P_t x + x^T r_t + q_t`, `P_T = Q_T`, `r_T = l_{x,T}`, `q_T = 0`. Define `S_t = R_t + B_t^T P_{t+1} B_t`; minimizer `u* = -K_t x_t - k_t` with `K_t = S_t^{-1}(B_t^T P_{t+1} A_t + N_t^T)` (feedback) and `k_t = S_t^{-1}(l_{u,t} + B_t^T P_{t+1} g_t + B_t^T r_{t+1})` (feedforward). Plug back to get `P_t, r_t, q_t` (`q_t` only needed if you want the optimal cost). Returns a **time-varying linear feedback controller**; unchanged by zero-mean i.i.d. noise. **"Power of DP: complexity increases cubically as `dim([x_t;u_t])` increases, but linearly as `T` increases! But cannot easily handle state or action constraints."**
- **S26-S28 (SQP).** Initialize a trajectory `x^(1), u^(1)`. Each iteration `i`: (1) affinize dynamics around the *current trajectory* (explicitly "NOT linearization around some fixed equilibrium point"): `x_{t+1} ~ f_t(x^i,u^i) + nabla f_t(x^i,u^i) [x - x^i; u - u^i]`; (2) second-order Taylor expansion of the cost; (3) affinize the constraints `d^min,(i) <= D^(i) z <= d^max,(i)` (figure: convexifying a circular keep-out zone into a half-plane, spacecraft collision-avoidance example); (4) solve the resulting QP with an extra **trust-region** constraint `||z_t - z_t^(i)|| <= eps` so the step does not leave the region where the approximation is valid; (5) converge when successive iterates are close enough.
- **S29 (initialization).** In SQP-MPC: reuse last step's solution shifted by one; manual heuristic; search (RRT-style); learning. Example: Neural-Swarm2 (Shi, Hoenig, Shi, Yue, Chung) uses AO-RRT initialization + SCP for multi-quadrotor planning with learned aerodynamic interactions.
- **S30 (SCP).** Boyd's general form (EE364b): nonconvex `min f_0(x)` s.t. `f_i(x) <= 0`, `h_j(x) = 0`; maintain estimate `x^(k)` and convex trust region `T^(k)`; convex approximation `f^_i`, affine approximation `h^_j` over `T^(k)`; `x^(k+1)` = solution of the approximate convex problem. **Summary: SQP/SCP is a local method and a heuristic: it can fail to find the optimal (or even a feasible) solution, results depend strongly on initialization, but it often works very well in practice.**
- **S31-S32 (iLQR).** Same linearization/quadratization as SQP, but instead of a generic QP solver it exploits the Riccati structure: one **backward pass** yields `u_t = -K_t^(i) x_t - k_t^(i)`; one **forward pass** rolls this *feedback* law out on the **real nonlinear dynamics** to get `x^(i+1), u^(i+1)`. The feedback structure is why it is fast and robust (the forward pass self-corrects linearization error). Often written in deviation coordinates `dx_t = x_t - x_t^(i)`. Constraints are not handled directly (need penalties / augmented Lagrangian).
- **S33-S34 (Newton / DDP).** Newton's method on `h(x)`: `x_{t+1} = argmin_x 1/2 (x-x_t)^T H (x-x_t) + g^T (x-x_t)` (majorize-minimize); GD is the special case `H = I/eta`. iLQR is an *approximate* Newton method on the unrolled objective `c_1(x_1,u_1) + c_2(f_1(x_1,u_1),u_2) + c_3(f_2(f_1(x_1,u_1),u_2),u_3) + ...` because it drops the second derivatives of `f_t`. Keeping the second-order expansion of `f_t` gives **DDP**. Scalar 2-step example: in `min_{u_1} c_1(u_1) + c_2(f_1(x_1,u_1))`, the term `nabla^2_{u_1} f_1` appears in `nabla^2_{u_1} c_2`. Summary: iLQR/DDP = (approximate) Newton for nonconvex TO, a QP without state/action constraints, solved by DP/Riccati, **complexity linear in the horizon** (vs cubic for a dense QP).
- **S35 (sampling-based TO/MPC).** Sample `N` control sequences from a distribution; roll them out on the nonlinear dynamics to get costs `C^(1..N)`; compute weights `w^(i)`; update the distribution; repeat until convergence. Instances: MPPI, CEM, CMA-ES.
- **S36 (MPPI).** Sample from `N(mu, Sigma)`; weights `w^(i) = exp(-C^(i)/lambda) / sum_j exp(-C^(j)/lambda)`, `lambda > 0` = temperature; `mu <- sum_i w^(i) u^(i)_{1:T}`; output `mu`.
- **S37 (CEM).** Sample from `N(mu, Sigma)`; keep the `K << N` best (elites); `mu = mean of elites`, `Sigma = empirical covariance of elites`; output `mu`.
- **S38 (CMA-ES / DMD-MPC).** Unified view: weights can be exponential, top-K, etc.; smoothed updates `mu <- (1-gamma_mu) mu + gamma_mu sum_i w^(i) u^(i)`, `Sigma <- (1-gamma_Sigma) Sigma + gamma_Sigma sum_i (u^(i)-mu)(u^(i)-mu)^T` (learning rates `gamma`). Even more general: any parameterized sampling distribution `N(theta)`, not necessarily Gaussian. (The slide's covariance line omits the weights `w^(i)`; the standard form is weighted.)
- **S39 (receding horizon + practice).** At `t+1` reuse `mu_t, Sigma_t` shifted by one index. Why increasingly popular: handles complex costs/dynamics (non-differentiable, DNN), massive GPU parallelism, easy to implement. **Number: 8192 samples, `H = 40`, ~80 Hz on a laptop GPU (GTX 1660 Ti).** Demo: Crazyflie 2.1 under external wind with a swinging drag plate. References shown: Williams et al. "Information Theoretic MPC for Model-Based Reinforcement Learning" (MPPI pseudo-code) and Sacks et al. "Deep Model Predictive Optimization" (Sacks, Rana, Huang, Spitzer, Shi, Boots).

---

## 3. Key equations and algorithms

Notation: `x_t in R^n`, `u_t in R^m`, `z_t = [x_t; u_t]`, horizon `T`, MPC horizon `H`.

### 3.1 Finite-horizon trajectory optimization (S6)

```
min_{x_{1:T}, u_{1:T}}  sum_{t=1}^{T} c_t(x_t, u_t)
s.t.  x_{t+1} = f_t(x_t, u_t)      (dynamics)
      x_t in X_t                    (state constraints, e.g. collision avoidance)
      u_t in U_t                    (input constraints, e.g. torque limits)
```
`T` fixed-finite, infinite, or a decision variable (time-optimal control).

### 3.2 MPC / receding-horizon control (S11-S12)

At each time `t`, with measured `x_t`:
```
min_{u_{t:t+H-1}}  sum_{h=0}^{H-1} c_{t+h}(x_{t+h}, u_{t+h}) + V_t(x_{t+H})
s.t.  x_{t+h+1} = f_{t+h}(x_{t+h}, u_{t+h}),  h = 0..H-1
      x_{t+h} in X_{t+h},                    h = 1..H
      u_{t+h} in U_{t+h},                    h = 0..H-1
```
Apply `u_t = u*_{t|t}`; discard the rest; re-solve at `t+1` warm-started from the shifted previous solution. `V_t` = terminal cost / cost-to-go / value function; a good `V_t` allows a small `H`. [reconstructed remark] If `V_t` were the exact optimal cost-to-go, `H = 1` would already be optimal; this is the Bellman equation.

### 3.3 QP form of TO (S14)

```
min_z  sum_{t=1}^{T} 1/2 z_t^T C_t z_t + z_t^T l_t
s.t.   x_{t+1} = F_t z_t + g_t,        t = 1..T-1
       d_t^min <= D_t z_t <= d_t^max,   t = 1..T
```
Dense solve cost ~ `O((T (n+m))^3)`; sparse/banded interior-point or ADMM (OSQP) solvers exploit the block-banded structure to get roughly linear-in-`T` cost in practice [reconstructed remark].

### 3.4 Standard discrete-time LQR (S16-S19)

Problem: `min sum_{t=1}^{T} 1/2 x_t^T Q_t x_t + 1/2 u_t^T R_t u_t`, `x_{t+1} = A_t x_t + B_t u_t`, `Q_t >= 0`, `R_t > 0`.

Value-function ansatz `V_t(x) = 1/2 x^T P_t x`. Bellman recursion:
```
V_t(x_t) = min_u  1/2 x_t^T Q_t x_t + 1/2 u^T R_t u + V_{t+1}(A_t x_t + B_t u)
         = min_u  1/2 x_t^T (Q_t + A_t^T P_{t+1} A_t) x_t
                  + 1/2 u^T (R_t + B_t^T P_{t+1} B_t) u + u^T B_t^T P_{t+1} A_t x_t
```
Set the gradient w.r.t. `u` to zero:
```
u*_t = -(R_t + B_t^T P_{t+1} B_t)^{-1} B_t^T P_{t+1} A_t x_t  =  -K_t x_t
P_t  = Q_t + A_t^T P_{t+1} A_t - A_t^T P_{t+1} B_t (R_t + B_t^T P_{t+1} B_t)^{-1} B_t^T P_{t+1} A_t
```
Algorithm: `P_T = Q_T`; for `t = T-1 .. 1`: compute `P_t` (backward pass), `K_t`; then online `u_t = -K_t x_t`. Optimal cost `V_1(x_1) = 1/2 x_1^T P_1 x_1`.

Infinite horizon, time-invariant: DARE `P = Q + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A`, `K = (R + B^T P B)^{-1} B^T P A`, `u = -K x`. If `(A,B)` stabilizable and `(A, Q^{1/2})` detectable, the DARE has a unique stabilizing solution and `rho(A - BK) < 1`. (Verified numerically on a double integrator with `dt = 0.1`, `Q = I`, `R = 0.1`: `rho(A-BK) = 0.899`.)

### 3.5 Stochastic LQR (S20)

`x_{t+1} = A_t x_t + B_t u_t + w_t`, `E[w_t] = 0`, `E[w_t w_t^T] = W`, i.i.d. Then `V_t(x) = 1/2 x^T P_t x + q_t` with the **same** `P_t, K_t`, and
```
q_T = 0,   q_t = q_{t+1} + 1/2 Tr(W P_{t+1}),   optimal expected cost = 1/2 x_1^T P_1 x_1 + q_1
```
This is certainty equivalence: additive zero-mean noise costs you a constant but does not change the controller. [reconstructed remark] It breaks for multiplicative / state-dependent noise, or for risk-sensitive objectives.

### 3.6 General LQR with cross term, linear cost terms and affine dynamics (S21-S24) -- numerically verified

Problem: `min sum_{t=1}^{T} 1/2 z_t^T C_t z_t + z_t^T l_t`, `x_{t+1} = A_t x_t + B_t u_t + g_t`, with
`C_t = [[Q_t, N_t],[N_t^T, R_t]]`, `l_t = [l_{x,t}; l_{u,t}]`. Convention: stage `T` counts only the state terms (terminal cost).

Ansatz `V_t(x) = 1/2 x^T P_t x + x^T r_t + q_t`. Initialize `P_T = Q_T`, `r_T = l_{x,T}`, `q_T = 0`. For `t = T-1 .. 1`:
```
S_t = R_t + B_t^T P_{t+1} B_t
K_t = S_t^{-1} (B_t^T P_{t+1} A_t + N_t^T)                       (feedback gain)
k_t = S_t^{-1} (l_{u,t} + B_t^T P_{t+1} g_t + B_t^T r_{t+1})     (feedforward)
P_t = Q_t + A_t^T P_{t+1} A_t - K_t^T S_t K_t
r_t = l_{x,t} + A_t^T (P_{t+1} g_t + r_{t+1}) - K_t^T S_t k_t
q_t = 1/2 g_t^T P_{t+1} g_t + g_t^T r_{t+1} + q_{t+1} - 1/2 k_t^T S_t k_t   (optional)
u_t = -K_t x_t - k_t
```
Output: a time-varying affine feedback law. Cost per step `O((n+m)^3)`; total `O(T (n+m)^3)`: linear in `T`. Verified: on a random `n=3, m=2, T=6` instance the rollout cost, `V_1(x_1)` from `(P_1, r_1, q_1)`, and an exact Newton solve over the stacked controls agree to `1e-15`.

### 3.7 SQP / SCP for nonconvex TO (S26-S30)

Given iterate `(x^(i), u^(i))`, build the QP data [reconstructed mapping]:
```
A_t^(i) = d f_t/d x |_(i),   B_t^(i) = d f_t/d u |_(i),   g_t^(i) = f_t(x_t^(i),u_t^(i)) - A_t^(i) x_t^(i) - B_t^(i) u_t^(i)
C_t^(i) = nabla^2 c_t |_(i),   l_t^(i) = nabla c_t |_(i) - C_t^(i) z_t^(i)
D_t^(i) z_t within [d^min,(i), d^max,(i)] = affinized inequality constraints (e.g. half-plane outside an obstacle)
```
Solve
```
min_z sum_t 1/2 z_t^T C_t^(i) z_t + z_t^T l_t^(i)
s.t.  x_{t+1} = A_t^(i) x_t + B_t^(i) u_t + g_t^(i)
      d_t^min,(i) <= D_t^(i) z_t <= d_t^max,(i)
      || z_t - z_t^(i) || <= eps                (trust region)
```
Set `(x^(i+1), u^(i+1))` = QP solution; stop when `||z^(i+1) - z^(i)||` is small. [reconstructed practice] Adapt `eps` by the ratio of actual vs predicted cost decrease; if `C_t^(i)` is indefinite, use a Gauss-Newton / PSD projection so each subproblem stays convex. SCP generalizes: any convex approximation of `f_i`, affine approximation of `h_j` inside a convex trust region.

Initialization options: shift previous MPC solution; hand-designed guess; sampling-based planner (RRT / AO-RRT); learned proposal (a policy network).

### 3.8 iLQR (S31-S32), explicit backward pass [reconstructed, Tassa et al. 2012 convention]

Deviation variables `dx = x - x^(i)`, `du = u - u^(i)`. With next-step value expansion `V'_x, V'_xx` and cost derivatives `c_x, c_u, c_xx, c_ux, c_uu`, dynamics Jacobians `f_x, f_u`:
```
Q_x  = c_x  + f_x^T V'_x
Q_u  = c_u  + f_u^T V'_x
Q_xx = c_xx + f_x^T V'_xx f_x        (+ V'_x . f_xx  in DDP)
Q_ux = c_ux + f_u^T V'_xx f_x        (+ V'_x . f_ux  in DDP)
Q_uu = c_uu + f_u^T V'_xx f_u        (+ V'_x . f_uu  in DDP)
kappa_t = -Q_uu^{-1} Q_u,   Kappa_t = -Q_uu^{-1} Q_ux         (du* = kappa_t + Kappa_t dx)
V_x  = Q_x  - Kappa_t^T Q_uu kappa_t
V_xx = Q_xx - Kappa_t^T Q_uu Kappa_t
```
(Slide convention `u_t = -K_t x_t - k_t` in absolute coordinates corresponds to `K_t = -Kappa_t`, and `k_t` absorbing the nominal terms; both are the same affine law.) Forward pass with line search `alpha in (0,1]`:
```
x^_1 = x_1;  u^_t = u_t^(i) + alpha kappa_t + Kappa_t (x^_t - x_t^(i));  x^_{t+1} = f_t(x^_t, u^_t)
```
Accept if the true cost decreased (compare against the predicted decrease `-alpha sum_t kappa_t^T Q_u - alpha^2/2 sum_t kappa_t^T Q_uu kappa_t`); otherwise shrink `alpha`. Regularize `Q_uu + rho I` (or `V'_xx + rho I`) when `Q_uu` is not positive definite. Constraints: box constraints on `u` via a projected/box-QP in the backward pass (control-limited DDP), general constraints via penalties or augmented Lagrangian (AL-iLQR / ALTRO). Per iteration: one backward Riccati sweep `O(T (n+m)^3)` + one forward simulation.

### 3.9 Newton view and DDP (S33-S34)

Newton step on `h(x)`: `x_{k+1} = argmin_x 1/2 (x-x_k)^T H (x-x_k) + g^T (x-x_k)`, `g = nabla h(x_k)`, `H = nabla^2 h(x_k)`; GD is `H = I/eta`. Unrolled TO objective in the controls only: `J(u) = c_1(x_1,u_1) + c_2(f_1(x_1,u_1),u_2) + c_3(f_2(f_1(x_1,u_1),u_2),u_3) + ...`. Its exact Hessian contains `nabla^2 f_t` terms (chain rule); iLQR drops them (Gauss-Newton-like), DDP keeps them:
```
x_{t+1} ~ f_t + nabla f_t [dx; du] + 1/2 (nabla^2 f_t . [dx; du]) [dx; du]
```
DDP has locally quadratic convergence; iLQR is typically linear-to-superlinear but cheaper and usually good enough [reconstructed remark].

### 3.10 Sampling-based TO/MPC (S35-S39)

Generic loop: sample `u^(1..N)_{1:H} ~ p_theta`; roll out on `f` (parallel on GPU); costs `C^(i) = sum_t c_t(x_t^(i), u_t^(i))`; weights `w^(i)`; update `theta`; repeat; return `mu`.

**MPPI** (Gaussian, softmax weights):
```
w^(i) = exp(-C^(i)/lambda) / sum_j exp(-C^(j)/lambda),   lambda > 0
mu <- sum_i w^(i) u^(i)_{1:H}
```
`lambda -> 0`: picks the single best sample (greedy, high variance); `lambda -> inf`: uniform average (no improvement). [reconstructed] In Williams et al. 2017 the per-sample cost is `S(E^k) = sum_t q(x_t) + lambda u_{t-1}^T Sigma^{-1} eps_{t-1}^k + phi(x_T)`, the weights subtract the baseline `beta = min_k S` for numerical stability (`w^k = exp(-(S^k - beta)/lambda) / eta`), the update is `u_t <- u_t + sum_k w^k eps_t^k`, `u_0` is sent to the actuators, and the sequence is shifted (`u_{t-1} <- u_t`, last element re-initialized). The `lambda u^T Sigma^{-1} eps` term is the control cost that falls out of the free-energy / KL derivation.

**CEM** (elite update): keep the `K << N` lowest-cost samples; `mu = (1/K) sum_{elites} u^(i)`; `Sigma = (1/K) sum_{elites} (u^(i) - mu)(u^(i) - mu)^T`; iterate a few times per control step.

**CMA-ES / DMD-MPC** (smoothed, weighted):
```
mu    <- (1 - gamma_mu) mu + gamma_mu sum_i w^(i) u^(i)
Sigma <- (1 - gamma_Sigma) Sigma + gamma_Sigma sum_i w^(i) (u^(i) - mu)(u^(i) - mu)^T
```
Receding horizon: at `t+1` shift `mu_t, Sigma_t` by one index and reuse. Practical knobs: `N` (8192 on a laptop GPU in the slide), `H` (40), `lambda`, `Sigma` (exploration noise per actuator), number of inner iterations, and time-correlated noise / spline parameterization of `u_{1:H}` to keep samples smooth [reconstructed practice].

---

## 4. Claims and numbers worth remembering

1. "MBRL and optimal control are essentially both solving" the same constrained finite-horizon TO problem; "MBRL is basically optimal control with an unknown model." (S6-S7)
2. Cost minimization "is where RL started" (S5); `T` as a decision variable = time-optimal control (S6).
3. Double integrator with a circular obstacle: nonconvexity comes only from the obstacle; SCP converges in ~4 iterations. Unicycle: nonconvexity from obstacle **and** bilinear dynamics; ~12 SCP iterations. (S8-S9)
4. MPC: solve an `H`-step problem with `H << T` at every step, execute only `u*_{t|t}`; it is implicitly closed loop; **a better terminal cost-to-go `V_t` allows a shorter `H`**; `V_t` from heuristics, offline learning, or online estimation. (S11-S12)
5. Generic QP: complexity cubic in `T` and in `dim([x;u])`; solvers OSQP, Gurobi. (S14)
6. LQR = QP with no state/action constraints -> analytic DP; returns **feedback gains**, not just an action sequence; **complexity cubic in `dim([x;u])` but linear in `T`; cannot easily handle constraints.** (S15, S18, S24)
7. Infinite-horizon LQR: DARE; `rho(A - BK) < 1` under stabilizability/detectability. (S19)
8. Additive zero-mean i.i.d. noise does not change the LQR policy; adds `q_t = q_{t+1} + 1/2 Tr(W P_{t+1})`. (S20, S24)
9. SQP/SCP: affinize around the *current trajectory*, not a fixed equilibrium; trust region; **heuristic: may fail to find optimal or even feasible solutions, depends on initialization, often works very well.** Initialization: shifted previous solution, heuristic, RRT-style search (AO-RRT + SCP in Neural-Swarm2), learning. (S26-S30)
10. iLQR: one Riccati backward pass + one forward simulation with the real nonlinear dynamics per iteration; fast and robust because the forward pass uses the feedback gains; constraints need penalties / augmented Lagrangian. (S31-S32)
11. iLQR is an approximate Newton method (drops `nabla^2 f_t`); DDP keeps it; GD = Newton with `H = I/eta`; iLQR/DDP complexity linear in horizon. (S33-S34)
12. Sampling-based MPC (MPPI/CEM/CMA-ES): handles non-differentiable costs and DNN dynamics, GPU-parallel, easy to implement; **8192 samples, `H = 40`, ~80 Hz on a laptop GTX 1660 Ti**; Crazyflie 2.1 flying under wind with a swinging drag plate. (S35-S39)
13. MPPI weight `w^(i) = softmax(-C^(i)/lambda)`, `lambda` = temperature; CEM uses top-`K` elites; CMA-ES/DMD-MPC add learning rates `gamma_mu, gamma_Sigma`. (S36-S38)
14. Referenced works: Neural-Fly (title), Neural-Swarm2 (AO-RRT + SCP), Williams et al. "Information Theoretic MPC for Model-Based RL" (MPPI), Sacks et al. "Deep Model Predictive Optimization", Boyd EE364b sequential convex programming slides.

Attribution note: the 80 Hz figure appears on slide 39 next to both the Williams et al. and Sacks et al. references and the LeCAR Crazyflie photo; which paper it comes from is unverified.

---

## 5. Interview questions derivable from this lecture (with strong answers)

**Q1. Explain MPC in two minutes and why you execute only the first action.**
MPC solves, at every control tick, a short-horizon trajectory-optimization problem from the current measured state: minimize the sum of `H` stage costs plus a terminal cost-to-go `V(x_{t+H})`, subject to the dynamics model and state/input constraints. You apply only `u*_{t|t}`, then re-solve at `t+1` warm-started from the shifted solution. Executing only the first action is what turns an open-loop plan into a feedback law: the next solve sees the actual `x_{t+1}` including model error and disturbances, so the plan is continuously corrected. Executing the whole `H`-step sequence open loop would let errors accumulate for `H` steps; executing one step and re-planning bounds them to one step. The practical trade-off is compute: you need the solve to finish inside one control period (e.g. 1-10 ms at 100-1000 Hz for an arm), which drives the choice of solver (QP vs iLQR vs sampling) and horizon.

**Q2. Why can LQR be solved analytically while a general constrained QP cannot, and what extra do you get from LQR?**
Without state/input constraints, the Bellman recursion stays quadratic: if `V_{t+1}` is quadratic and the dynamics are affine, the minimization over `u` is an unconstrained quadratic with a closed-form minimizer `u = -K_t x - k_t`, and substituting it back keeps `V_t` quadratic (Riccati recursion). Constraints break this because the minimizer becomes piecewise-affine and the value function piecewise-quadratic (that is what explicit MPC enumerates). What you get from LQR beyond an action sequence is a **time-varying feedback gain** `K_t` for free: the controller is `u_t = -K_t x_t - k_t`, so it rejects disturbances along the trajectory without re-solving. That is also the reason iLQR's forward pass is robust, and why an LQR/TVLQR tracker around a planned trajectory is the standard way to execute an open-loop plan.

**Q3. Derive the discrete-time Riccati recursion for standard LQR.**
Ansatz `V_{t+1}(x) = 1/2 x^T P_{t+1} x`. Bellman: `V_t(x) = min_u 1/2 x^T Q x + 1/2 u^T R u + 1/2 (Ax + Bu)^T P_{t+1} (Ax + Bu)`. Expand and group: `1/2 x^T (Q + A^T P_{t+1} A) x + 1/2 u^T (R + B^T P_{t+1} B) u + u^T B^T P_{t+1} A x`. Gradient in `u`: `(R + B^T P_{t+1} B) u + B^T P_{t+1} A x = 0`, so `u* = -K_t x` with `K_t = (R + B^T P_{t+1} B)^{-1} B^T P_{t+1} A`. Substitute: `P_t = Q + A^T P_{t+1} A - A^T P_{t+1} B (R + B^T P_{t+1} B)^{-1} B^T P_{t+1} A`, with `P_T = Q_T`. Cost per step is a few `(n+m)`-sized matrix products and one `m x m` solve, so `O(T (n+m)^3)`.

**Q4. Compare the computational complexity of a dense QP, LQR/iLQR and sampling-based MPC as horizon and state dimension grow.**
Dense QP over the stacked trajectory: variables scale as `T (n+m)`, so a naive factorization is `O(T^3 (n+m)^3)`; the slide says "cubically as `T` or `dim` increases". Structured solvers (banded KKT, OSQP/ADMM, Riccati-based interior point) recover roughly linear-in-`T` cost but constraints still add iterations. LQR/iLQR/DDP exploit the DP structure directly: linear in `T`, cubic in `n+m`, and no constraint handling. Sampling-based MPC costs `O(N H)` model evaluations per iteration, embarrassingly parallel, independent of differentiability, but sample complexity grows with `m * H` (curse of dimensionality in the action-sequence space), so it is best for low-`m` systems or when combined with a good warm start and a low-dimensional parameterization of `u_{1:H}`. Rule of thumb: arm with `n = 14, m = 7`, `H = 20-50`: iLQR at 100 Hz to 1 kHz in C++ is realistic; MPPI at 50-100 Hz on a GPU with 4k-16k samples; a general constrained QP at 100 Hz needs a structured solver.

**Q5. What is the difference between SQP/SCP and iLQR/DDP? They both linearize.**
Both build a linear-quadratic approximation around the current trajectory. SQP/SCP hands the whole approximate problem, including affinized state/input constraints and a trust region, to a generic QP solver, then takes the QP solution as the next iterate. iLQR instead solves the approximate problem by a Riccati backward pass (cheap, linear in `T`) and, crucially, does the update by **forward-simulating the resulting feedback law on the true nonlinear dynamics**, so the next iterate is always dynamically feasible and linearization error is corrected within the same iteration. That is why iLQR converges fast and robustly. The price is constraint handling: SQP treats constraints natively; iLQR needs penalties, augmented Lagrangian (AL-iLQR, ALTRO) or box-constrained backward passes. DDP is iLQR plus the second-order dynamics terms `V'_x . f_xx`, making it a true Newton method.

**Q6. When would you pick DDP over iLQR?**
When the dynamics are strongly nonlinear over the horizon (contacts, large rotations, aerodynamics) and you are close to convergence, DDP's second-order dynamics terms give quadratic convergence and better final accuracy. In most robotics MPC loops you are warm-started and only run 1-3 iterations per tick, so iLQR's Gauss-Newton-like update is adequate and cheaper (no dynamics Hessians, which are `n x (n+m) x (n+m)` tensors). Also `V'_x . f_xx` can make `Q_uu` indefinite, so DDP needs more regularization. I default to iLQR with analytic or autodiff Jacobians and revisit DDP only if convergence stalls.

**Q7. Explain MPPI: the weights, the temperature, the covariance, and the control-cost term. What happens as `lambda -> 0` or `-> inf`?**
Sample `N` perturbation sequences `eps^k ~ N(0, Sigma)` around the nominal `u_{1:H}`, roll out, compute `S^k = sum_t q(x_t) + lambda u_{t-1}^T Sigma^{-1} eps_{t-1}^k + phi(x_H)`, subtract the minimum `beta` for numerical stability, weight `w^k = exp(-(S^k - beta)/lambda)/eta`, update `u_t <- u_t + sum_k w^k eps_t^k`. The weights are a softmax over negative cost: `lambda -> 0` collapses to the single best rollout (greedy, high variance, jittery control); `lambda -> inf` averages all samples equally (no improvement). `Sigma` sets the exploration magnitude per actuator; too small and you never find a way around an obstacle, too large and the average of the samples is a poor control. The `lambda u^T Sigma^{-1} eps` term is the KL/free-energy control cost from the information-theoretic derivation; it penalizes deviating from the nominal and keeps the update a proper importance-sampled expectation. In practice you add a warm start (shift by one), smooth or time-correlated noise, and a few inner iterations per tick.

**Q8. CEM vs MPPI vs CMA-ES: how do you choose, and how do you pick `N`, `K`, `H`?**
All three are the same loop with different weighting/update rules: CEM = top-`K` elites with hard 0/1 weights and a full covariance refit; MPPI = exponential weights, usually fixed covariance; CMA-ES/DMD-MPC = weighted mean and covariance with learning rates. CEM adapts the covariance so it is good for one-shot planning with few iterations and multimodal costs; MPPI is smoother for real-time receding-horizon control because the update is a soft average and the covariance is fixed. `N` is set by the GPU budget and the control period (the slide's 8192 samples at 80 Hz is a good anchor); `K` around 5-10% of `N`; `H` long enough to see the consequence of the current action (for an assembly insertion maybe 0.5-1 s at 50 Hz = 25-50 steps) and short enough that model error over the horizon stays below the tolerance; a learned terminal value lets you shorten `H`.

**Q9. Why does the terminal cost-to-go matter and how would you obtain it?**
The MPC objective is `sum_{h<H} c + V(x_{t+H})`. If `V` is the true optimal cost-to-go, any `H >= 1` gives the optimal policy (Bellman). If `V = 0`, the controller is myopic beyond `H` and can drive itself into states that are cheap now but expensive later (e.g. approaching a hole fast, then being unable to decelerate). Sources: (a) heuristics, e.g. distance-to-goal or an LQR quadratic `1/2 x^T P x` from the DARE around the goal, which is exact for the linearized system and gives stability guarantees; (b) offline learning, e.g. a critic trained from logged or simulated rollouts (the value functions of hw4's DQN/SAC are exactly such objects); (c) online estimation. In a learning pipeline the learned `V` is what lets you trade an expensive long-horizon optimizer for a short one at deployment, so its accuracy directly sets how short `H` can be, and errors in `V` show up as systematic behavior differences that the evaluation stage must detect.

**Q10. What changes in LQR when the dynamics have additive Gaussian noise? When does that reasoning break?**
Nothing in the controller: the same `P_t, K_t`; only the value gains a constant `q_t = q_{t+1} + 1/2 Tr(W P_{t+1})`, because `E[w^T P w] = Tr(W P)` and the cross terms vanish for zero-mean noise. That is certainty equivalence. It breaks when the noise is multiplicative or depends on `x, u` (then `W` enters the Riccati recursion and the gain becomes more cautious), with partial observability (you need an estimator; LQG separates estimation and control, but only for linear-Gaussian), with non-quadratic or risk-sensitive costs, and with constraints, where noise makes hard constraints probabilistic and you need tube or stochastic MPC. For sim2real this means additive process-noise injection alone does not change what an LQR-type controller wants to do; parameter uncertainty (mass, friction) does.

**Q11. Where does nonconvexity come from in a trajectory-optimization problem, and how do you convexify it?**
Three usual sources: (1) obstacle / keep-out constraints (the complement of a convex set is nonconvex), (2) nonlinear dynamics (bilinear terms like `v cos(theta)`, contact complementarity), (3) nonconvex costs (e.g. orientation errors on SO(3), min of distances). The lecture's double-integrator example has only (1); the unicycle has (1) + (2). Convexification: affinize dynamics around the current trajectory (SQP/SCP/iLQR); replace an obstacle circle by the supporting half-plane at the closest point (the spacecraft figure); keep a trust region so the linearization remains valid; for contacts use complementarity relaxations or mode sequences. All of these are local, so the initialization decides which local optimum you get.

**Q12. Your MPC solver fails to converge or returns infeasible at runtime. What does the deployed system do?**
Design for it up front: (1) warm start from the shifted previous solution so most ticks need 1-2 iterations; (2) soften state constraints with slack variables and large penalties so the QP is always feasible, and only keep input limits hard; (3) run the solver with a hard iteration/time budget and a monotone-acceptance line search so a partial solve is still a descent step; (4) keep the last feasible plan and execute its next element (the plan already carries feedback gains if it came from iLQR); (5) have a watchdog that falls back to a safe controller (hold position with impedance control, or LQR to the last safe state) when the solver returns NaNs, violates limits, or misses its deadline for `k` ticks; (6) log every fallback with the state, so the evaluation pipeline can turn them into regression tests. The systems-level point is that solver health is a first-class signal that should flow into the data pipeline.

**Q13. Why is a trust region needed in SQP and how would you adapt it?**
The QP is built from a Taylor expansion valid only near `z^(i)`. Without a bound on the step the QP can jump to a point where the linearized obstacle half-plane has rotated away, the affinized dynamics are wrong, and the "improvement" is fictitious, so the iteration oscillates or diverges (the unicycle example needs 12 iterations even with one). The trust region `||z - z^(i)|| <= eps` keeps steps inside the validity region. Adaptation is standard trust-region logic: compute the ratio `rho = (true cost decrease)/(model-predicted decrease)`; if `rho` is close to 1 grow `eps` (e.g. x2), if `rho` is small or negative shrink it (x0.5) and reject the step. A merit function that includes constraint violation is used for the ratio when constraints are present.

**Q14. Infinite-horizon LQR: how do you choose `Q` and `R`, and what conditions guarantee a stabilizing gain?**
Conditions: `(A,B)` stabilizable (uncontrollable modes are stable) and `(A, Q^{1/2})` detectable (unstable modes are penalized). Then the DARE has a unique positive semidefinite stabilizing solution and `rho(A - BK) < 1`. Tuning: Bryson's rule as a starting point, `Q_ii = 1/(max acceptable x_i)^2`, `R_jj = 1/(max acceptable u_j)^2`, then iterate on closed-loop simulations: raise `R` to reduce actuator saturation and noise amplification, raise `Q` entries for the errors that matter (e.g. tool-tip position vs joint velocity). For an arm you often design in task space (a linearization around the target pose) and map to joint torques with the Jacobian; the gain schedule from the finite-horizon backward pass (TVLQR) is what you use along a planned trajectory rather than a single DARE gain.

**Q15. "Dynamics matters": give a concrete example of what goes wrong when a planner ignores dynamics.**
The lecture's pair: the same start/goal/obstacle problem yields a smooth arc for the double integrator and a very different, curvature-limited path for the unicycle; a geometric planner that ignores the nonholonomic constraint produces paths with lateral motion the unicycle cannot execute, so the tracking controller either fails or grazes the obstacle. In manipulation the analog is planning a fast insertion in joint-position space without torque limits or contact dynamics: the low-level controller saturates, the trajectory lags, and a position-controlled insertion turns into a jam. That is why a learned policy trained on kinematic demonstrations should be evaluated on the dynamic system, and why data for imitation learning should come from executions that respected the true dynamics.

**Q16. MPC/trajectory optimization versus a learned policy (BC, VLA) for a precision task: how do you decide, and how do you combine them?**
Decide by what you can model versus what you can collect. MPC wins when you have a good dynamics model, an explicit cost, and hard constraints (joint/torque/force limits, keep-out zones), and it gives you interpretability and guarantees; it loses when perception is the bottleneck (contact geometry of a new part, deformable cables) or the cost is hard to write. A learned policy wins when demonstrations are cheap and the task is perceptually rich, but it has no constraint guarantees and its failure modes are silent. In practice I combine them in three ways: (1) hierarchy: the learned policy outputs a short reference (an action chunk, exactly hw3's action chunking), and an MPC/TVLQR/impedance tracker executes it under constraints at high rate; (2) the learned policy as proposal/warm start for the optimizer, or a learned value as the MPC terminal cost, so the optimizer only refines; (3) MPC as the expert/teacher: generate demonstrations or DAgger labels in simulation with an MPC that has privileged state, then distill into a vision policy. Note the structural link: an action chunk of length `k` executed open loop is an MPC with `H = k` that skips re-planning for `k` steps; temporal ensembling of overlapping chunks is a cheap way to recover some of the receding-horizon feedback.

**Q17. How would you use sampling-based MPC with a learned dynamics model, and what can go wrong?**
Replace `f` with a learned model (ensemble or latent dynamics) and run MPPI/CEM on GPU batches; this is the bridge to the next lecture (MBRL, PETS-style planning). The main failure is model exploitation: the optimizer finds action sequences where the learned model is optimistic and wrong, especially outside the training distribution. Mitigations: ensemble disagreement as a cost penalty or as a cap on the horizon; short horizons plus a learned value; trajectory sampling across ensemble members (average cost over models); constraining actions to the data support. From a pipeline perspective the planner is also a data-collection engine: the states where the ensemble disagrees are the most valuable states to collect next, which turns MPC into an active-learning loop.

**Q18. Using an optimal controller as a data-generation engine: what design decisions ripple downstream?**
An MPC/iLQR expert in simulation gives unlimited, consistent, near-optimal demonstrations with privileged state, and it can serve as the DAgger labeler. Decisions that propagate: (1) the expert's cost weights define the behavior style the student will imitate (aggressive vs conservative approach speeds), so they become a hidden hyperparameter of the dataset; (2) the expert is deterministic, so demonstrations lack the action diversity a multimodal policy needs, and you should inject state noise / reset diversity (DART-style) or the student will be brittle; (3) if the expert uses privileged information the student cannot observe, the imitation gap appears as a systematic failure in specific states, which DAgger fixes only if the expert can label off-distribution states, which MPC can; (4) an expert that is too good in sim and exploits sim physics (penetration, ideal friction) poisons sim2real. Therefore evaluation must compare student vs expert on the same held-out scenes, on the real system as well, and data valuation should down-weight demonstrations whose expert cost was anomalous.

**Q19. Walk me through implementing iLQR in numpy for a 2-DoF arm; where do the numerical problems come from?**
Loop: (1) forward-simulate the nominal `u` to get `x`; (2) compute `f_x, f_u` (finite differences, analytic, or autodiff) and cost derivatives per step; (3) backward pass computing `Q_x, Q_u, Q_xx, Q_ux, Q_uu`, gains `kappa_t, Kappa_t`, and `V_x, V_xx` from `T-1` down to `1`; (4) forward pass with line search `alpha in {1, 0.5, 0.25, ...}` using `u = u_nom + alpha kappa + Kappa (x - x_nom)` on the true dynamics, accept if the cost decreased, otherwise shrink `alpha`; (5) stop when the cost change is below tolerance. Numerical problems: `Q_uu` not positive definite (regularize with `rho I`, increase `rho` on failed line searches, decrease on success), badly scaled costs (normalize state/action units), long horizons with an unstable open-loop system (the forward pass diverges; shorten horizon or initialize with a stabilizing controller), and finite-difference Jacobians with discontinuous contact dynamics (use smooth contact models or sampling-based methods instead).

**Q20. What is the practical difference between "linearizing around an equilibrium" and "linearizing around a trajectory"?**
Around an equilibrium you get a single time-invariant `(A,B)` and one LQR gain, valid only near that operating point; this is classical stabilization. Around a trajectory you get time-varying `(A_t, B_t, g_t)` along the nominal path and the general LQR recursion with feedforward `k_t` and gains `K_t` (TVLQR); it is valid along the whole motion and is what SQP and iLQR do at every iteration. The slide stresses the distinction because students tend to linearize once at the goal and then wonder why the controller fails far from it.

**Q21. How does the lecture's taxonomy map to what runs on a real robot at different rates?**
Typical stack: a planner/TO (SQP or iLQR, 1-20 Hz) produces a reference with feedback gains; an MPC or TVLQR tracker (100-1000 Hz) executes it; a joint-level torque/impedance loop (1-4 kHz) handles the physics. Sampling-based MPC can replace the middle layer when dynamics are non-differentiable and a GPU is on the robot. A learned policy usually sits at the planner level (1-30 Hz) producing action chunks. Every layer below the learned policy is where constraints and safety live, so evaluation must exercise the full stack, not just the policy in isolation.

---

## 6. How this connects to the Agile Robots job

Company context used here is limited to what the job brief states: Agile Robots SE, Munich (production site in Kaufbeuren, 2300+ employees), mission "bridge AI and robotics with force-moment sensing + image processing for intelligent precision assembly". Any further statement about the company's internal control stack is **unverified** and is phrased below as a general engineering assumption.

1. **MPC vs learned policies for precision assembly.** Insertion, screwing and peg-in-hole are constraint-dominated tasks (force limits, keep-out zones, tolerances) where classical optimal control still sets the bar for reliability, while perception and part variability push toward learned (VLA / diffusion / chunked BC) policies. The lecture gives the vocabulary for the hybrid a senior engineer should propose: learned policy proposes an action chunk or a reference trajectory; an MPC/TVLQR/impedance tracker with hard constraints executes it at high rate; a learned value function shortens the MPC horizon. Force-moment sensing enters as a state-dependent cost or constraint in the MPC stage cost (`c_t` includes wrench error), which is exactly the `X_t`/`c_t` design decision from slide 6.
2. **Action chunking is receding-horizon control without re-planning.** hw3's action chunking and this lecture's MPC are the same object with different re-planning periods. That framing lets you reason about a data decision (chunk length in the training set) as a control decision (effective `H` and feedback latency), a good example of the "decision at one stage affects another" systems thinking the role asks for.
3. **Optimal control as a data-generation engine.** iLQR/SCP/MPPI experts with privileged state in MuJoCo/Isaac Sim can generate unlimited demonstrations and DAgger labels for imitation learning and VLA post-training, and can be run on procedurally generated scenes. The lecture's numbers (8192 samples, `H = 40`, 80 Hz on a laptop GPU) are the anchor for how cheap this is. The pipeline consequences (expert cost weights become dataset hyperparameters, deterministic experts need injected diversity, sim-exploiting experts poison sim2real) are the kind of trade-offs to bring up unprompted.
4. **Data valuation via value functions and model disagreement.** The terminal cost-to-go `V_t` learned from offline data (slide 12) and ensemble disagreement in MBRL planners double as data-value signals: states where `V` is uncertain or the dynamics ensemble disagrees are where new data has the highest marginal value. This links optimal control to the coreset/active-learning items in the "beneficial" list.
5. **Evaluation frameworks.** An MPC with the true simulator model is a strong, interpretable baseline for every learned policy; cost-based metrics (`sum c_t`, constraint violations, solver fallbacks) are objective evaluation signals in sim and on hardware. Because sampling-based MPC tolerates non-differentiable costs, the same cost can be used as an evaluation metric and as a planner objective, keeping evaluation and data generation consistent.
6. **Sim2real and real-to-sim.** LQR's certainty-equivalence result tells you additive noise randomization alone does not change what an optimal controller does, while parameter uncertainty (mass, friction, compliance) does; that argues for system identification / residual-dynamics learning (Neural-Fly style) as the real-to-sim step, followed by domain randomization on the identified parameters. Feedback gains from iLQR/TVLQR are what make sim-generated trajectories executable on real hardware despite model error.
7. **Deployment.** The lecture's practical MPC points (warm start by shifting, terminal cost, trust region, solver time budgets, GPU-parallel rollouts) translate directly into the "reliable, automatic deployment on robotic platforms" responsibility: real-time budgets, fallbacks when a solver fails, C++ inner loops with Python orchestration, and logging solver health as a first-class data stream for the next training round.
8. **Interview-simulation use.** Expect a systems interviewer to probe Q1, Q4, Q9, Q12, Q16 and Q18 above; a research-scientist interviewer to probe Q3, Q5, Q7, Q10; and a coding round to ask for a numpy LQR/iLQR or CEM/MPPI loop on a double integrator (Q19), which depends only on numpy and is consistent with the toolchain constraint of the simulation.
