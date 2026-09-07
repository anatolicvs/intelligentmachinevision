# Lecture digest: CMU 16-831 L12 "Introduction to Model-based RL and Control"

**Source:** `sim/materials/Lecture_12-MBRL_Intro.pdf` (42 slides), CMU 16-831 Introduction to Robot Learning, Spring 2024, instructor Guanya Shi (LeCAR lab, CMU Robotics Institute). Several early slides are credited to CS285 (UC Berkeley); stability slides cite Astrom and Murray, *Feedback Systems*.

**How this digest was produced:** every slide was read as an image. Equations were transcribed from the slides and, where the rendering was ambiguous, reconstructed from standard control theory (marked "reconstructed"). All closed-form solutions, the PI disturbance-rejection claim, the LQR example and the 2-D drone linearization in Section 3 were re-derived numerically with numpy (RK4 integration, backward Riccati ODE, finite-difference Jacobians) before being written down. Paper details beyond what the slides show are marked "from memory, unverified".

**Position in the course:** first lecture of Topic Group 5 (model-based RL). It (a) motivates MBRL/control versus model-free RL, (b) surveys real-world MBRL/control systems and the four ways to combine MFRL with models, and (c) covers Part 1 of the topic group: control-theory basics (stability, Lyapunov, robustness/ISS, adaptive control, LQR, linearization, feedback linearization). Part 2 (MPC, discrete LQR, SQP/SCP, iLQR/DDP, sampling-based MPC) is L13 (`lecture_L13_optimal_control.md`, if a teammate wrote it); Part 3 (model learning, Dreamer, MBRL+MFRL) is later in the course and not in our materials.

---

## 1. Outline of the deck

| Slides | Block | Content |
|---|---|---|
| 1-3 | Front matter | Title (Neural-Fly, MIT van Rees fluid dynamics, UW off-road racer as motivating pictures); recording reminder; course structure (Topic group 5 = MBRL). |
| 4-6 | Recap: model-free RL | RL objective; REINFORCE; pros/cons of trial and error. |
| 7-11 | Why models | When we know or can learn the dynamics; the MBRL/control recipe; notation (RL vs control); goals of model-based control; the unified optimal-control problem; open-loop planning vs closed-loop policy; "MBRL = optimal control with an unknown model". |
| 12-17 | Real-world applications | Without learning: Apollo 11, Boston Dynamics Atlas, off-road sampling-based MPC. With learning: champion drone racing (perception + dynamics residuals), Neural-Fly (meta-learned model + adaptive control), Iterative Residual Policy (learned delta-dynamics for rope whipping). |
| 18-22 | MFRL + MBRL/control | Four ways to combine: (1) learn a simulator and do MFRL (real -> sim -> real); (2) hybrid/residual (Residual RL, CAJun); (3) MFRL conditioned on or augmented by a model (RMA, DATT); (4) MFRL filtered/guarded by model-based control (CBF safety filter, SafeDPA). |
| 23-24 | Topic-group outline | Part 1 control basics; Part 2 decision-making with known dynamics; Part 3 learning unknown dynamics. |
| 25-27 | Control theory basics | Goals of feedback design; why continuous time; 2-D drone running example; intuitive meaning of stability, robust, adaptive, linearization, LQR. |
| 28-32 | Stability | Definitions (stable, asymptotically stable, exponentially stable); single-integrator and double-integrator examples (P and PD control); Lyapunov functions. |
| 33-35 | Uncertainty and adaptation | Disturbances, robust control, input-to-state stability (ISS), integral (PI) control as the simplest adaptive control; general adaptive-control recipe; MIAC vs MRAC. |
| 36 | Trajectory tracking | PD feedback + feedforward acceleration; error dynamics. |
| 37-38 | Linear systems and LQR | Closed loop A - BK, Hurwitz condition; continuous-time LQR, Riccati equation, optimal and stable. |
| 39-41 | Linearization | Jacobian linearization about an equilibrium (and about a non-equilibrium point); 2-D drone linearized at hover; feedback linearization (cancel a known nonlinearity g(x)). |
| 42 | Thank you | -- |

---

## 2. Key ideas slide-by-slide (condensed)

**S1 Title.** Two model forms frame the whole lecture: continuous time `xdot = dx/dt = f(x,u)` and discrete time `x_{t+1} = f(x_t, u_t)`. Motivating images: quadrotor aerodynamics in wind (Neural-Fly), fluid dynamics (MIT van Rees lab), off-road vehicle dynamics (UW racer). Message: dynamics are everywhere and often partially known.

**S4 Recap: RL objective (CS285 slide).** Trajectory distribution `p_theta(tau) = p(s_1) prod_t pi_theta(a_t|s_t) p(s_{t+1}|s_t,a_t)`; objective `theta* = argmax E_{tau ~ p_theta}[sum_t r(s_t,a_t)]`. The same objective holds for model-free and model-based RL; model-free RL treats `p(s'|s,a)` as unknown and "does not even attempt to learn it".

**S5 REINFORCE.** (1) sample trajectories from `pi_theta`; (2) `grad J ~= sum_i (sum_t grad log pi_theta(a_t^i|s_t^i)) (sum_t r(s_t^i,a_t^i))`; (3) `theta <- theta + alpha grad J`. Loop: generate samples -> fit a model to estimate return -> improve policy. No dynamics model anywhere.

**S6 Pros/cons of trial and error.** High variance; poor sample complexity; hard to analyze; safety dilemma ("you have to try before knowing it is wrong/fatal"); very general with no structural assumptions, so given enough time it performs well; but "too general", so may not be optimal for specific problems.

**S7 What if we know the transition dynamics?** Often we do: games (Atari, Go, chess, DOTA2), first principles (rigid-body dynamics), simulators (MuJoCo logo). Often we can learn them: offline system identification (fit unknown parameters of a known model structure), offline model learning (fit a general model to data), online learning (fit parameters online). "Knowing the model often makes things better/easier."

**S8 MBRL and control recipe.** "Get the transition dynamics, then figure out how to choose actions." Deterministic continuous-time and discrete-time models, each with stochastic versions. Notation: control uses `x` (state), `u` (input), `c` (cost) - Pontryagin; RL uses `s`, `a`, `r` - Bellman. `x in R^n`, `u in R^m`.

**S9 Goals of model-based control.** Given a model, design a *feedback* policy `u = pi(x)` to: stabilize/regulate to a reference `x_d`; track a trajectory `x_d(t)`; **minimize a cost function - "it is where RL started"**; adapt to uncertainty; be robust to disturbances. Examples: Neural-Fly (Science Robotics 2022), DATT (CoRL 2023 oral, star-shaped trajectory tracking in wind).

**S10 The unified problem.** MBRL and optimal control both solve
`min_{x,u} sum_{t=1}^T c_t(x_t,u_t)  s.t.  x_{t+1} = f_t(x_t,u_t),  x_t in X_t,  u_t in U_t`.
`c_t` cost, `X_t` state constraints (e.g. collision avoidance), `U_t` control constraints (actuation limits), `T` horizon: fixed finite, infinite, or itself a decision variable (then it is a time-optimal control problem).

**S11 Open loop vs closed loop.** Open-loop trajectory optimization (planning) produces `x_{1:T}, u_{1:T}`, normally handed to a low-level feedback tracker - "can we directly execute `u_{1:T}`?" (No, in general: model error and disturbances accumulate.) Closed-loop policy optimization finds `u = pi(x)`. **"MBRL is basically optimal control with an unknown model."** Deeper course: CMU 16-745 (Zac Manchester).

**S12-14 Applications without learning.** Apollo 11 trajectory optimization and control (optimal + robust control). Boston Dynamics Atlas (trajectory optimization + MPC). Off-road autonomy: sampling-based MPC ("Model Predictive Control for Aggressive Driving Over Uneven Terrain", Han, Liu, Li, Spitzer, Shi, Boots).

**S15 Application with learning: champion-level drone racing** (Kaufmann, Bauersfeld, Loquercio, Mueller, Koltun, Scaramuzza, *Nature* 2023). Learns both a *perception residual* and a *dynamics residual* (residual force and torque) from real-world experience, plugs them into the simulator, trains the control policy with RL in sim, deploys. On-slide pipeline numbers: IMU 200 Hz, VIO 100 Hz, camera + gate detector 30 Hz, Kalman filter -> observed state at 100 Hz -> control policy (MLP 2 x 128) at 100 Hz.

**S16 Neural-Fly** (O'Connell, Shi, Shi, Azizzadenesheli, Anandkumar, Yue, Chung, *Science Robotics* 7(66), eabm6597, 2022). Fast adaptation to time-varying wind: meta-learned dynamics model + adaptive control. Video shows flight through a gate at 2.2 m/s and 4.6 m/s wind (wind scale 0-8 m/s on the slide).

**S17 Iterative Residual Policy** (Chi, Burchfiel, Cousineau, Feng, Song; Columbia + TRI). Goal-conditioned dynamic rope/cloth manipulation ("whipping the rope to a target point"). Learns a *delta dynamics network*: given the observed trajectory `T_i` and sampled delta actions `delta a_i`, predict trajectories; pick the best `delta a_i*`; execute `a_{i+1} = a_i + delta a_i*`; iterate (three iterations shown converging on the target).

**S18 MFRL + MBRL, example 1: learn a simulator and do MFRL.** Real (collect data, learn the model) -> Sim (MFRL) -> Real (deploy). Drone-racing figure reused. "Philosophical question: is MFRL + sim2real MBRL or MFRL?"

**S19 Example 2a: Residual RL** (Johannink, Bahl, Nair, Luo, Kumar, Loskyll, Ojea, Solowjow, Levine). Algorithm: for each episode, sample exploration noise `N`, sample `s_0`; each step: `u_t = pi_theta(s_t) + N_t`; executed action `u'_t = u_t + pi_H(s_t)` (hand-engineered controller); `s_{t+1} ~ p(.|s_t,u'_t)`; store `(s_t,u_t,s_{t+1})`; optimize `theta` with off-policy RL on replay samples. Siemens block-insertion rig; real-world learning curves show residual RL reaching higher return than "only RL" within ~3K timesteps.

**S20 Example 2b: CAJun** (Yang, Shi, Meng, Yu, Zhang, Tan, Boots; UW, CMU, Google DeepMind): continuous adaptive jumping with a learned centroidal controller. Two hybrid architectures: (1) **superposition** `pi_m(x) + pi_RL(x)` with control regularization and online adaptation; (2) **hierarchical** high-level RL `pi_RL(x)` feeding a low-level model-based controller `pi_m(x, pi_RL)`.

**S21 Example 3: MFRL conditioned on / augmented by a model.** **RMA** (Kumar, Fu, Pathak, Malik): Phase 1 in sim, an environment-factor encoder `mu` maps privileged factors `e_t` (mass, COM, friction, terrain height, motor strength) to a latent `z_t` used by the base policy; Phase 2, an adaptation module `phi` regresses `z_hat_t` from the last 50 proprioceptive state-action pairs (`x_{t-51..t-1}, a_{t-51..t-1}`). **DATT**: a feedforward encoder embeds the reference trajectory `p^d_{t..t+H}` (in body frame), a nominal model + L1 adaptive control produces a disturbance estimate `d_hat_t`, and the policy outputs desired collective thrust `f_Sigma` and body rate `omega` to a low-level controller.

**S22 Example 4: MFRL filtered/guided/guarded by model-based control.** Control barrier function (CBF) safety layer: plant `s_{t+1} = f(s_t) + g(s_t) a_t`, executed action `u^CBF + u^RL` (Cheng, Orosz, Murray, Burdick, "End-to-End Safe RL through Barrier Functions..."). Safe Deep Policy Adaptation (Xiao, He, Dolan, Shi) shown adapting around car/chair/box/large-chair obstacles.

**S23-24 Topic-group outline.** Part 1 (this lecture): stability and Lyapunov, uncertainty and robust control, adaptive control, linear systems and continuous-time LQR, linearization. Part 2: MPC, discrete-time LQR, SQP/SCP, iLQR/DDP, sampling-based MPC. Part 3: model learning, policy optimization with the learned model, deep MBRL (Dreamer, MBRL+MFRL).

**S25 Why continuous time.** Control theory "rigorously defines and analyzes" the goals on S9. Continuous time is used because (1) stability concepts are easier to define and (2) the physical world is continuous.

**S26 2-D drone (planar quadrotor).** State `x = [p; v; theta; omega] in R^6`, input `u = [T; tau] in R^2`, gravity `g_vec = [0; -g]`. Total thrust `T = T_1 + T_2`, torque `tau = (T_2 - T_1) d`. Dynamics: `pdot = v`, `m vdot = m g_vec + T [-sin theta; cos theta]`, `thetadot = omega`, `J omegadot = tau`. Hover equilibrium `v = 0, theta = 0, omega = 0, T = g ~= 9.81, tau = 0` (the slide implicitly sets `m = 1`).

**S27 Intuition before math.** Stability: perturbed from equilibrium, does it come back? Robust control: model is wrong and "not learnable". Adaptive control: model is wrong but "learnable". Linearization: linearize the term `T[-sin theta; cos theta]`. LQR: optimal policy for the linearized model.

**S28-29 Stability definitions** (Section 3). Stable = nearby starts stay nearby forever; asymptotically stable = stable + converges; exponentially stable = converges at least as fast as `alpha ||b-a|| e^{-beta t}`. For linear systems asymptotic and exponential stability coincide.

**S30 Single integrator** `xdot = u`. `u = 0`: closed loop `xdot = 0`, `x(t) = x(0)`, stable (not asymptotically). `u = -kx`: `x(t) = e^{-kt} x(0)`, exponentially stable - the **proportional (P) controller**. Cartoon: ball on a hill (unstable), flat table (stable), bowl (exponentially stable).

**S31 Double integrator** `xddot = u`. `u = 0`: NOT stable (`x(0)=0, xdot(0)=eps` gives `x(t) = eps t`). `u = -x`: only stable, `x(t) = x(0) cos t + xdot(0) sin t` (undamped oscillation). `u = -x - 2 xdot`: exponentially stable, `x(t) = x(0) e^{-t} + (x(0)+xdot(0)) t e^{-t}` - the **PD controller**; "damping terms for energy dissipation".

**S32 Lyapunov methods.** High-dimensional stability analysis by solving ODEs is intractable; instead find an energy-like positive-definite `V: R^n -> R_{>=0}`. Informal: `Vdot <= 0` stable; `Vdot < 0` asymptotically stable; `Vdot <= -alpha V` exponentially stable (sufficient conditions). Example: `xdot = u`, `u = -Kx`, `V = 1/2 x^T x`, `Vdot = -x^T K x <= -2 lambda_min(K) V`, so exponentially stable if `K` is positive definite.

**S33 Uncertainty, ISS.** `xdot = f(x,u) + d`, disturbance `d` may be time-varying or state/action dependent. Robust control: robustness to *bounded* disturbance. Input-to-state stability: converge not to 0 but to an error ball proportional to the disturbance. Textbooks: Zhou and Doyle *Essentials of Robust Control*; Dullerud and Paganini *A Course in Robust Control Theory*.

**S34 Integral control.** `xdot = u + d` with `u = -kx`: `x(t) = e^{-kt} x(0) + (d/k)(1 - e^{-kt})` - ISS with steady-state error `d/k`; "exponential stability implies robustness". Add an integral term `u = -2x - int x`: differentiating the closed loop gives `xddot = -2 xdot - x`, exponentially stable, the disturbance is gone - the **PI controller**. Integral control handles constant or slowly varying disturbances and is "the most simple adaptive control".

**S35 Adaptive control recipe.** Unknown parameters `a`, estimate `a_hat`. System `xdot = f(x,u,a(t))`; policy `u = pi(x, a_hat; theta_pi)`; adaptation law `a_hat_dot = A(a_hat(0:t), x(0:t), u(0:t); theta_A)` (discrete analogues). **MIAC** (model identification adaptive control, e.g. L1 adaptive control): system ID while running, wants `a_hat -> a` "in a good way"; intuitive but stability/robustness are tricky. **MRAC** (model reference adaptive control, e.g. integral control): an ideal reference model defines desired closed-loop behaviour; no explicit system ID; `a_hat -> a` "is neither necessary nor important".

**S36 Trajectory tracking.** `xddot = u`, track `x_d(t)`: `u = -K_P (x - x_d) - K_D (xdot - xdot_d) + xddot_d`. The last term is **feedforward** (desired acceleration); for setpoints `xdot_d = xddot_d = 0`. With `e = x - x_d` the error dynamics are `eddot + K_D edot + K_P e = 0`, so the feedforward term is what makes tracking error, not absolute state, go to zero. "Intuition: predicting feature."

**S37 Linear systems.** `xdot = Ax + Bu`, `u = -Kx`, `K in R^{m x n}` gain matrix, closed loop `xdot = (A - BK) x = A_CL x`. Exponentially stable iff `A_CL` is Hurwitz (all eigenvalues have strictly negative real part); "stable if only non-positive" (slide simplification: zero-real-part eigenvalues must also be non-defective). How to design `K`: gain tuning or LQR.

**S38 LQR.** `min_u J = int_0^inf x^T Q x + u^T R u  s.t. xdot = Ax + Bu`. Solution `u = -K* x`, `K* = R^{-1} B^T P`, with `P > 0` solving the algebraic Riccati equation `A^T P + P A + Q = P B R^{-1} B^T P`. Derived by dynamic programming (HJB) or calculus of variations (PMP). "You don't have to solve it - just call LQR functions in Python or Matlab." Under mild assumptions on `A, B, Q, R`, `A - BK*` is Hurwitz: LQR is optimal *and* stable. Discrete-time derivation via DP comes in the next lecture.

**S39 Linearization.** About an equilibrium `(x_e, u_e)` with `f(x_e,u_e) = 0`: `A = df/dx|_(x_e,u_e)`, `B = df/du|_(x_e,u_e)`, `xdot ~= A (x - x_e) + B (u - u_e)`. About a non-equilibrium point: add the affine term `f(x_e,u_e)`. Used in the next lecture for SQP/SCP/iLQR/DDP.

**S40 2-D drone linearized at hover** (Section 3 for the matrices). Result: `pdot = v`, `vdot = [-g theta; T - g]`, `thetadot = omega`, `omegadot = tau` - the lateral channel is a chain of integrators `tau -> omega -> theta -> v_x -> p_x`, the vertical channel `T -> v_y -> p_y`.

**S41 Feedback linearization.** For `xdot = Ax + B(u + g(x))` with `g(x)` nonlinear but *known* (it "could be anything - a neural network, an LLM"), define the auxiliary input `u' = u + g(x)`; then `xdot = Ax + Bu'` is linear, design `u'` (e.g. LQR) and map back `u = u' - g(x)`. Reference: Slotine and Li, *Applied Nonlinear Control*.

---

## 3. Key equations and algorithms (clean)

Notation: `x in R^n` state, `u in R^m` input, `||.||` Euclidean norm. Where the slide rendering was ambiguous the standard form is given and marked *reconstructed*.

### 3.1 Dynamics models and the RL/control objective
```
Continuous time:   xdot = f(x, u)              (stochastic: xdot = f(x,u) + w)
Discrete time:     x_{t+1} = f(x_t, u_t)       (stochastic: x_{t+1} ~ p(. | x_t, u_t))

RL objective (holds for MFRL and MBRL alike):
  p_theta(tau) = p(s_1) prod_{t=1}^{T} pi_theta(a_t | s_t) p(s_{t+1} | s_t, a_t)
  theta* = argmax_theta  E_{tau ~ p_theta} [ sum_t r(s_t, a_t) ]

REINFORCE:
  1. sample {tau^i} from pi_theta
  2. grad_theta J ~= sum_i ( sum_t grad_theta log pi_theta(a_t^i|s_t^i) ) ( sum_t r(s_t^i, a_t^i) )
  3. theta <- theta + alpha grad_theta J
```

### 3.2 The unified optimal-control / MBRL problem
```
  min_{x_{1:T}, u_{1:T}}  sum_{t=1}^{T} c_t(x_t, u_t)
  s.t.  x_{t+1} = f_t(x_t, u_t)      (dynamics)
        x_t in X_t                    (state constraints, e.g. collision avoidance)
        u_t in U_t                    (input constraints, e.g. torque limits)
```
`T` fixed and finite, infinite, or a decision variable (time-optimal control). Open-loop solution = trajectory `x_{1:T}, u_{1:T}` (planning); closed-loop solution = policy `u = pi(x)`. MBRL = this problem with `f` unknown and learned.

### 3.3 Stability definitions (Astrom and Murray)
Closed-loop system `xdot = f(x, pi(x)) = f_CL(x)`, solution `x(t, a)` from `x(0) = a`.
```
Stable (Lyapunov):        for all eps > 0 exists delta > 0:
                          ||b - a|| < delta  =>  ||x(t,b) - x(t,a)|| < eps   for all t >= 0
                          (equilibrium a: ||x(t,b) - a|| < eps)
Asymptotically stable:    stable and lim_{t->inf} ||x(t,b) - x(t,a)|| = 0
Exponentially stable:     asymptotically stable and
                          ||x(t,b) - x(t,a)|| <= alpha ||b - a|| e^{-beta t},   alpha, beta > 0
Linear systems:           asymptotic  <=>  exponential
Input-to-state stable (informal, reconstructed):
                          ||x(t)|| <= alpha ||x(0)|| e^{-beta t} + gamma sup_s ||d(s)||
```
Note: the slide's ISS line literally reads `... + gamma ||b - a||`; the standard definition has the second term proportional to the disturbance bound `sup ||d||`, which is the meaning the following slide uses ("error ball proportional to error/disturbance").

### 3.4 Worked examples (all verified numerically)
```
Single integrator xdot = u, equilibrium x = 0
  u = 0      : x(t) = x(0)                       stable only
  u = -k x   : x(t) = e^{-k t} x(0)              exponentially stable  (P controller)

Double integrator xddot = u, equilibrium (x, xdot) = (0, 0)
  u = 0          : x(t) = x(0) + xdot(0) t                  unstable (drifts)
  u = -x         : x(t) = x(0) cos t + xdot(0) sin t        stable only (undamped)
  u = -x - 2xdot : x(t) = x(0) e^{-t} + (x(0)+xdot(0)) t e^{-t}   exp. stable (PD, critically damped:
                   characteristic polynomial s^2 + 2s + 1 = (s+1)^2)

Disturbed single integrator xdot = u + d,  d constant
  P  : u = -k x        -> x(t) = e^{-k t} x(0) + (d/k)(1 - e^{-k t}),  steady-state error d/k  (ISS)
  PI : u = -2x - int_0^t x -> differentiate: xddot + 2 xdot + x = 0,  x -> 0, integral -> d
       (integral state converges to the disturbance: implicit estimation = simplest adaptive control)

Trajectory tracking for xddot = u:
  u = -K_P (x - x_d) - K_D (xdot - xdot_d) + xddot_d
  e = x - x_d  =>  eddot + K_D edot + K_P e = 0     (exp. stable for K_P, K_D > 0)
```

### 3.5 Lyapunov sufficient conditions
```
V : R^n -> R_{>=0}, positive definite (V(0)=0, V(x)>0 otherwise), Vdot = grad V . f_CL(x)
  Vdot <= 0            => stable
  Vdot <  0 (x != 0)   => asymptotically stable
  Vdot <= -alpha V     => exponentially stable  (V(t) <= V(0) e^{-alpha t})

Example: xdot = u, u = -K x, V = 1/2 x^T x
  Vdot = x^T xdot = -x^T K x <= -lambda_min(K) ||x||^2 = -2 lambda_min(K) V
  => exponentially stable if K (symmetric) positive definite; ||x(t)|| <= ||x(0)|| e^{-lambda_min(K) t}
```

### 3.6 Adaptive control recipe
```
                 Continuous                                   Discrete
System      xdot = f(x, u, a(t))                        x_{t+1} = f(x_t, u_t, a_t)
Policy      u = pi(x, a_hat; theta_pi)                  u_t = pi(x_t, a_hat_t; theta_pi)
Adaptation  a_hat_dot = A(a_hat(0:t), x(0:t), u(0:t); theta_A)   a_hat_{t+1} = A(a_hat_{1:t}, x_{1:t}, u_{1:t}; theta_A)

MIAC (model identification, e.g. L1 adaptive control): explicit online system ID, wants a_hat -> a.
MRAC (model reference, e.g. integral control): drive closed loop toward a reference model; no ID needed.
```

### 3.7 Linear systems and continuous-time LQR
```
xdot = A x + B u,  u = -K x  =>  xdot = (A - BK) x = A_CL x
Exponentially stable  <=>  A_CL Hurwitz (all eigenvalues Re < 0)

LQR:  min_u  J = int_0^inf ( x^T Q x + u^T R u ) dt,   Q >= 0, R > 0,  s.t. xdot = Ax + Bu
      u* = -K* x,   K* = R^{-1} B^T P,
      A^T P + P A + Q - P B R^{-1} B^T P = 0     (continuous-time algebraic Riccati equation, P > 0)
      Guarantee (reconstructed standard conditions): if (A,B) stabilizable and (A, Q^{1/2}) detectable,
      the stabilizing solution P exists and A - BK* is Hurwitz.  Optimal cost J* = x(0)^T P x(0).

Verified example: double integrator A=[[0,1],[0,0]], B=[0;1], Q=I, R=1
      P = [[sqrt3, 1],[1, sqrt3]],  K* = [1, sqrt3] ~= [1, 1.732]
      closed-loop poles -sqrt3/2 +- 0.5 j  (damping ratio 0.866, natural frequency 1)
```

### 3.8 Linearization and the planar drone
```
Equilibrium (x_e, u_e): f(x_e, u_e) = 0
  A = df/dx |_(x_e,u_e),  B = df/du |_(x_e,u_e)
  xdot ~= A (x - x_e) + B (u - u_e)                  (about an equilibrium)
  xdot ~= A (x - x_e) + B (u - u_e) + f(x_e, u_e)    (about any point; used by SQP/SCP/iLQR/DDP)

Planar drone (m = 1, J = 1 as on the slides), x = [p_x, p_y, v_x, v_y, theta, omega], u = [T, tau]:
  pdot = v,  vdot = [0; -g] + T [-sin theta; cos theta],  thetadot = omega,  omegadot = tau
  df/dx = [[0,0,1,0,     0,     0],          df/du = [[0,      0],
           [0,0,0,1,     0,     0],                   [0,      0],
           [0,0,0,0,-T cos theta,0],                  [-sin theta, 0],
           [0,0,0,0,-T sin theta,0],                  [ cos theta, 0],
           [0,0,0,0,     0,     1],                   [0,      0],
           [0,0,0,0,     0,     0]]                   [0,      1]]
  At hover (theta = 0, T = g):  vdot = [-g theta; T - g],  thetadot = omega,  omegadot = tau
  Controllability matrix [B, AB, ..., A^5 B] has rank 6 (verified): hover is controllable with 2 inputs.

Feedback linearization:  xdot = A x + B (u + g(x)),  g known
  u' = u + g(x)  =>  xdot = A x + B u'  (linear);  design u' (e.g. LQR), then u = u' - g(x)
```

### 3.9 Residual RL (Johannink et al.), as on the slide
```
Require: learnable policy pi_theta, hand-engineered controller pi_H
for episode n = 0..N-1:
    initialise exploration noise process N;  sample s_0
    for t = 0..H-1:
        u_t  = pi_theta(s_t) + N_t              # residual
        u'_t = u_t + pi_H(s_t)                  # executed = hand-designed + residual
        s_{t+1} ~ p(. | s_t, u'_t)
        store (s_t, u_t, s_{t+1}) in replay R   # note: stores the residual u_t, not u'_t
        sample transitions from R; optimise theta with off-policy RL
```

### 3.10 Iterative Residual Policy (Chi et al.), as on the slide
```
Given goal and an initial open-loop action a_0:
repeat:
    execute a_i, observe trajectory T_i
    sample candidate deltas {delta a_i}
    delta-dynamics network predicts T_hat_i(delta a_i | T_i, delta a_i)
    delta a_i* = argmin_{delta a_i}  distance(T_hat_i, goal)
    a_{i+1} = a_i + delta a_i*
```
The network predicts *how the trajectory changes* with a change in action (a Jacobian-like local model), which is far easier to learn than absolute rope dynamics.

---

## 4. Claims and numbers worth remembering

1. **"MBRL is basically optimal control with an unknown model."** Both solve `min sum c_t(x_t,u_t)` subject to dynamics and constraints; the only difference is whether `f` is given, identified, or learned.
2. **Model-free RL's cost is variance, sample complexity, opacity and safety**: you must try an action before you know it is fatal. Its virtue is generality - no structural assumptions - "given enough time, good performance", but "too general" to be optimal for specific problems.
3. **Three ways to obtain a model** (S7): known from first principles / simulator; offline system identification (few parameters of a known structure); offline model learning (general function class); online adaptation of parameters.
4. **Four ways to combine MFRL with models** (S18-22): learn a simulator then MFRL (real -> sim -> real); hybrid/residual (superposition or hierarchical); condition/augment the policy with model information (RMA latent, DATT disturbance estimate); filter/guard the policy with model-based safety (CBF).
5. **Drone-racing pipeline numbers** (S15): IMU 200 Hz, VIO 100 Hz, camera and gate detector 30 Hz, Kalman-filtered state and policy at 100 Hz, policy is a 2 x 128 MLP; learned perception residual and dynamics residual make the simulator faithful enough for zero-shot transfer to beat human champions (Nature 2023).
6. **Neural-Fly**: Science Robotics 7(66), 2022; wind tunnel 0-8 m/s scale, demonstrations at 2.2 and 4.6 m/s shown; meta-learned residual aerodynamics + adaptive control; generalizes to time-varying wind.
7. **Residual RL beats "only RL"** on a Siemens block-insertion task in real-world learning curves within a few thousand timesteps (the x-axis on the slide runs to ~3K); the hand-engineered controller supplies the coarse motion, RL learns the contact-rich residual.
8. **RMA** regresses the environment latent from the last 50 proprioceptive state-action pairs; privileged factors in sim are mass, COM, friction, terrain height, motor strength.
9. **Stability hierarchy**: stable (stay close) < asymptotically stable (converge) < exponentially stable (converge at rate `e^{-beta t}`). For linear systems the last two coincide. **Exponential stability implies robustness (ISS)**: bounded disturbance gives a bounded error ball.
10. **P on a single integrator is exponentially stable; P on a double integrator is only marginally stable (undamped oscillation); PD is needed** - "damping terms for energy dissipation". `u = -x - 2 xdot` is critically damped (double pole at -1).
11. **Integral control = the simplest adaptive control.** It removes constant/slow disturbances; with P only, steady-state error is `d/k`.
12. **Feedforward term `xddot_d`** converts tracking of a moving reference into regulation of the error `e`; without it the PD loop lags a moving target.
13. **Lyapunov**: `Vdot <= 0 / < 0 / <= -alpha V` gives stable / asymptotic / exponential; for `xdot = -Kx` with `V = 1/2 x^T x`, `Vdot <= -2 lambda_min(K) V`.
14. **LQR**: `K* = R^{-1} B^T P`, `P` from the ARE `A^T P + P A + Q = P B R^{-1} B^T P`; optimal *and* closed-loop stable under mild assumptions; "just call the LQR function". Double-integrator example: `K* = [1, sqrt3]`, damping ratio 0.866.
15. **Linearization about a non-equilibrium point keeps the affine term `f(x_e,u_e)`** - this is the local model that SQP/SCP/iLQR/DDP iterate on (next lecture).
16. **Feedback linearization** cancels a known nonlinearity `g(x)` (which may itself be a neural network) via `u = u' - g(x)`; then any linear design applies to `u'`.
17. **MIAC vs MRAC**: identification-based adaptation (L1) wants parameter convergence; reference-model adaptation (integral control) does not need `a_hat -> a`.
18. **Why continuous time in the theory**: stability is easier to define and "the physical world is continuous"; discrete time is what we implement.

---

## 5. Interview questions derivable from this lecture (with strong answers)

**Q1. Model-free vs model-based RL: how do you choose for a robotic assembly cell?**
Strong answer: They optimize the same objective; the difference is whether you exploit `p(s'|s,a)`. Model-free is general but pays in variance, sample complexity and safety - you discover a fatal action by executing it, which is unacceptable on a 7-axis arm pressing a connector into a PCB. For assembly the rigid-body part of the dynamics is known from first principles, the low-level control is a solved problem (impedance/admittance + PD + feedforward), and the *unknown* part is contact: friction, tolerances, part variation. So I would use a model-based backbone (trajectory optimization or MPC on the nominal model, with a compliance controller) and put learning where the model is wrong: a residual policy, a learned contact/insertion model, or a learned high-level policy conditioned on force-torque history. Model-free RL directly on torques from scratch is the last resort. The concrete decision rule: how much of the dynamics is known and how expensive is a failed trial. Both point toward a hybrid for precision assembly.

**Q2. Write the general optimal-control problem and map each term onto peg-in-hole insertion.**
Strong answer: `min sum_t c_t(x_t,u_t)` s.t. `x_{t+1} = f_t(x_t,u_t)`, `x_t in X_t`, `u_t in U_t`. For insertion, `x` = end-effector pose and twist plus measured wrench (and possibly a latent for hole offset), `u` = Cartesian velocity or impedance setpoint, `c_t` = distance to insertion depth + penalty on lateral force + control effort, `X_t` = no collision with the fixture and force below a damage threshold (a hard constraint, not a cost), `U_t` = joint torque/velocity limits, `T` = free (time-optimal: insert as fast as safety allows). The key modelling decision is that `f_t` during contact is the part you do not know; you either identify it (compliance model, friction cone) or learn it.

**Q3. Why can't you just execute an optimized open-loop `u_{1:T}`?**
Strong answer: Because the plan is computed under a model and a nominal initial state; any model error, disturbance or state-estimate error integrates over the horizon (for a double integrator a velocity error `eps` becomes position error `eps t` - the S31 `u = 0` example is exactly an open-loop plan with no feedback). The standard fix is a hierarchy: the planner supplies `x_{1:T}, u_{1:T}` as *feedforward*, a feedback tracker (PD/LQR around the plan) corrects deviations, and re-planning (MPC) closes the loop at the planning level. The S36 tracking law `u = -K_P e - K_D edot + xddot_d` is the minimal instance of that hierarchy. This is also the argument for why action chunks from an imitation policy need a compliant low-level tracker underneath.

**Q4. Define stable, asymptotically stable and exponentially stable. Why does the industry care about exponential rather than asymptotic?**
Strong answer: Stable: for every `eps` there is a `delta` so trajectories starting within `delta` stay within `eps` forever. Asymptotically stable: stable plus convergence. Exponentially stable: convergence bounded by `alpha ||x(0)|| e^{-beta t}`. For linear systems the last two coincide, for nonlinear systems they do not. Exponential stability matters because it gives *robustness*: with a bounded disturbance the state converges to a ball whose radius scales with the disturbance (ISS), e.g. the P-controlled integrator settles at `d/k`. Asymptotic stability alone gives no rate and therefore no such bound - a system can be asymptotically stable and still be destroyed by an arbitrarily small persistent disturbance. On a real robot every model is wrong, so I only accept controllers I can argue are exponentially stable (or at least ISS) in the nominal model.

**Q5. `xddot = u` with `u = -x`: is it stable? What does the derivative term do? Relate this to tuning a robot joint.**
Strong answer: `u = -x` gives `xddot = -x`, an undamped oscillator `x(t) = x(0) cos t + xdot(0) sin t`: it is Lyapunov stable but never converges - energy is conserved. Adding `-2 xdot` gives `s^2 + 2s + 1 = (s+1)^2`, critically damped, `x(t) = (x(0) + (x(0)+xdot(0)) t) e^{-t}`. The D term dissipates energy. On a joint with inertia `J`, `u = -K_P e - K_D edot` gives `J eddot + K_D edot + K_P e = 0`, natural frequency `sqrt(K_P/J)` and damping ratio `K_D / (2 sqrt(K_P J))`; I tune for damping ratio ~0.7-1 and a bandwidth below the first structural resonance and below what the sensor noise/sampling rate tolerates. Gravity and friction are handled by feedforward and an integral term, not by cranking `K_P`. In the ETH hw2 SO-100 PID exercises this is exactly what the gains do.

**Q6. Show with a Lyapunov function that `xdot = -Kx` is exponentially stable.**
Strong answer: Take `V = 1/2 x^T x`. Then `Vdot = x^T xdot = -x^T K x`. If `K` is symmetric positive definite, `x^T K x >= lambda_min(K) ||x||^2 = 2 lambda_min(K) V`, so `Vdot <= -2 lambda_min(K) V`, hence `V(t) <= V(0) e^{-2 lambda_min t}` and `||x(t)|| <= ||x(0)|| e^{-lambda_min t}`. The point of Lyapunov methods: you never solve the ODE, you certify an energy-like scalar decreases. This is also why learned controllers are hard to certify - you need a `V` for the closed loop with the network inside; neural Lyapunov / CBF methods are the research answer, and in practice we wrap learned policies in a model-based safety layer instead (Q15).

**Q7. What does integral action buy you and when does it hurt?**
Strong answer: With `xdot = u + d`, `u = -kx` leaves a steady-state error `d/k`. Adding `-int x` makes the closed loop `xddot + 2 xdot + x = 0` (for `u = -2x - int x`), so `x -> 0` and the integral state converges to `d`: integral control is implicit disturbance estimation, "the simplest adaptive control" (a form of MRAC). It removes constant or slowly varying offsets - gravity model error, cable drag, sensor bias. It hurts when the disturbance is fast (it lags and reduces phase margin), when actuators saturate (windup, requires anti-windup/clamping) and in contact: integrating a force error against a stiff surface winds up until the part slips or something breaks. For insertion I use integral action on the free-space approach and disable or tightly clamp it once contact is detected.

**Q8. Why does a tracking controller need the feedforward term `xddot_d`? Connect this to imitation-learning action chunks.**
Strong answer: Without feedforward, `u = -K_P (x - x_d) - K_D (xdot - xdot_d)` yields error dynamics driven by `xddot_d`: the loop must generate the required acceleration purely from error, so it lags any moving reference and the lag grows with reference acceleration. Adding `xddot_d` makes the error dynamics homogeneous, `eddot + K_D edot + K_P e = 0`, so error converges independent of the reference. In practice on an arm this is inverse dynamics feedforward `M(q) qddot_d + C + g`. A learned policy that emits an action chunk (as in hw3 / ACT / diffusion policy) is emitting a reference `x_d(t)` over a horizon; whether the robot can follow it depends on the tracker having feedforward and adequate bandwidth. So the action space and controller you choose at data-collection time (teleop with what tracker?) determines what the policy has to learn: if the demonstrations were tracked with lag, the policy learns to compensate the lag, and if you later change the tracker the policy's behaviour shifts. That is a systems-level coupling between collection and deployment I would pin down in a spec.

**Q9. State LQR, its solution, and what the guarantees depend on. How do you choose `Q` and `R`?**
Strong answer: `min int x^T Q x + u^T R u` s.t. `xdot = Ax + Bu`, `Q >= 0`, `R > 0`. Solution `u = -R^{-1} B^T P x` with `P > 0` the stabilizing solution of `A^T P + P A + Q - P B R^{-1} B^T P = 0`. It follows from HJB with a quadratic value-function ansatz `V = x^T P x` (or from Pontryagin). If `(A,B)` is stabilizable and `(A, Q^{1/2})` is detectable, `A - BK*` is Hurwitz: optimal and stable, with optimal cost `x_0^T P x_0`. `Q`, `R` are design knobs, not physics: Bryson's rule (`1/max_allowed^2` on the diagonal) as a start, then tune by looking at closed-loop poles, control saturation and sensitivity; `R` up means gentler control, `Q` up on a state means tighter regulation. Example I can do on a whiteboard: double integrator with `Q = I`, `R = 1` gives `K = [1, sqrt3]`, poles at `-0.87 +- 0.5j`. Beyond linear: iLQR/DDP re-linearize along a trajectory and solve a time-varying LQR each iteration (next lecture).

**Q10. Linearize the planar quadrotor about hover and discuss what it tells you.**
Strong answer: State `[p, v, theta, omega]`, input `[T, tau]`, `vdot = [0; -g] + T[-sin theta; cos theta]`, `thetadot = omega`, `J omegadot = tau`. At `theta = 0`, `T = mg`, the Jacobians give `vdot ~= [-g theta; (T - mg)/m]`, so the lateral channel is a pure integrator chain `tau -> omega -> theta -> v_x -> p_x` (four integrators, single input) and the vertical channel `T -> v_y -> p_y`. The system is controllable (rank 6) and decouples into two SISO chains, which is why cascaded PD/LQR works so well for hover. What the linear model hides: at large tilt thrust couples into both axes (`-T cos theta` term), thrust saturation, and unmodeled aerodynamics - which is exactly what Neural-Fly learns as a residual on top of this nominal model.

**Q11. What is feedback linearization, and where would a learned model sit in it? Risks?**
Strong answer: If `xdot = Ax + B(u + g(x))` with `g` known, set `u = u' - g(x)`; the plant seen by `u'` is linear and you design `u'` with LQR/pole placement. Robot arms are the canonical case: computed-torque control `tau = M(q)(v) + C(q,qdot) qdot + g(q)` turns each joint into a double integrator. A learned model can supply `g(x)` - e.g. a network for friction or contact residual - and the slide explicitly notes `g` "could be a neural network or an LLM, but known". Risks: cancellation is only as good as the model, so model error re-enters as a disturbance (need ISS/robust margins, or an adaptive term as in Neural-Fly); learned `g` may be inaccurate outside the training distribution, so I bound its output and monitor a residual statistic; and matched uncertainty is required (the error must enter through `B`), which fails for unmodelled dynamics in other channels.

**Q12. MIAC vs MRAC. How does this relate to RMA-style latent adaptation?**
Strong answer: Both follow the recipe: parameters `a` unknown, policy `pi(x, a_hat)`, adaptation law `a_hat_dot = A(history)`. MIAC (e.g. L1 adaptive control) explicitly identifies `a` online and wants `a_hat -> a`; intuitive but proving stability of the coupled estimation-control loop is hard, and persistent excitation is needed for convergence. MRAC (integral control is the degenerate case) drives the closed loop toward a reference model; `a_hat` need not converge to truth, only closed-loop behaviour matters. RMA is MRAC-flavoured: the adaptation module regresses a latent `z_hat` from 50 steps of proprioceptive history, and `z` is whatever the base policy needs, not a physical parameter. That design choice is why RMA transfers zero-shot from sim: the latent is trained with privileged sim factors (mass, COM, friction, terrain, motor strength) but deployment only requires the regressor from observable history. For our robots the analogous latent would be gripper/part properties and hole offset inferred from force-torque history.

**Q13. Explain residual RL and how you would set it up for a force-controlled insertion.**
Strong answer: The executed action is `u' = pi_H(s) + pi_theta(s)`, hand-engineered controller plus learned residual; store the residual `u_t` in the replay buffer and train `pi_theta` with off-policy RL. It works because `pi_H` (impedance controller with a search pattern) supplies a good prior that already reaches the neighbourhood of success, so exploration only has to fix contact-rich corrections; the slide's Siemens block-insertion curves show residual RL outperforming pure RL within a few thousand steps. Setup: state = pose, twist, filtered wrench, optionally hole-image crop; residual on Cartesian velocity or impedance setpoint (not torque) with a hard clip (e.g. +-2 mm, +-2 deg); reward = insertion depth progress minus lateral force penalty; safety via force thresholds that abort the episode. The controller `pi_H` must be frozen during training - if a controls engineer retunes it, the residual is now wrong, another cross-stage coupling.

**Q14. "Real -> sim -> real": how do you build the loop from the drone-racing paper and what does it change about the data you collect?**
Strong answer: Collect real trajectories with a baseline controller; fit residual models of what the simulator gets wrong - a dynamics residual (force/torque as a function of state and action) and a perception residual (the difference between ground-truth and estimated state, modelled empirically); inject both into the simulator; train the policy with model-free RL in the augmented simulator; deploy; repeat as the policy visits new states. The important pipeline consequence: the *value* of a real-world trajectory is now measured by how much it reduces sim-real residual error in the state region the policy actually visits, not by task success. So the collection plan is driven by model uncertainty (states where the residual model has high variance or extrapolates), which is a data-valuation metric I can compute offline, and the evaluation of the simulator (rollout error, closed-loop transfer gap) becomes a first-class CI metric alongside policy success rate.

**Q15. How do you make autonomous data-collection rollouts safe on a real arm?**
Strong answer: Example 4 from the lecture: guard the learned policy with model-based control. A control barrier function filter solves a small QP each step: minimally modify the policy action `u^RL` so that a safety set `h(x) >= 0` (joint limits, workspace, force limit via impedance model) stays forward-invariant, `hdot >= -alpha h`. This uses the nominal dynamics, which for an arm we know. Layered on top: force/torque thresholds that trigger a compliant retract, velocity caps that scale with proximity to obstacles, and a watchdog on the state estimator. This lets us run overnight autonomous rollouts, which is the cheapest way to scale robot data, and the filter's interventions are themselves logged as labels ("policy proposed unsafe action here"), which is useful curation signal.

**Q16. Superposition vs hierarchical hybrids (CAJun). What should the learned policy output?**
Strong answer: Superposition adds `pi_m(x) + pi_RL(x)` at the same level (like residual RL); hierarchical has RL output targets that a model-based low-level controller realises (CAJun: RL outputs centroidal targets, a learned centroidal controller does the leg control). The hierarchical form is usually better on real hardware because the low-level controller enforces physical constraints, runs at high rate, and gives the learned policy a low-dimensional, well-conditioned action space; the learned policy then runs at 10-50 Hz with a longer effective horizon. The cost: the interface constrains what RL can do, so the choice of action space is a design decision that has to be made *before* data collection, since demonstrations and rollouts are recorded in that action space. For manipulation I would pick end-effector delta pose plus a stiffness command (so the policy can modulate compliance) rather than joint torques.

**Q17. Sampling-based MPC: how does it work, when do you use it, and what is the compute budget?**
Strong answer: At each control step sample `K` perturbations around the previous control sequence, roll each through the model over horizon `H`, compute costs, and form the new sequence as a cost-weighted average (MPPI uses weights `exp(-cost/lambda)`); execute the first action and shift. It handles non-smooth costs, contacts and learned neural models directly because it needs no gradients, and it parallelises on a GPU; the slide's off-road racing uses it. Budget: `K x H` model evaluations per step - e.g. 1000 samples x 50 steps at 50 Hz is 2.5M evaluations/s, fine for an analytic or small-network model, not for a large one, which is why learned models for MPC must be cheap. Gradient-based (iLQR/SQP) wins when the model is smooth and you need precision; sampling wins when the model is a black box. Details of MPPI weights are from general knowledge, not this slide.

**Q18. "Is MFRL + sim2real model-based or model-free?"**
Strong answer: The optimizer is model-free, but the system is model-based: the simulator *is* the model, and everything that determines transfer - system identification, domain randomization ranges, learned residuals - is model engineering. The useful consequence is that model-based tools apply: you can evaluate and improve the model independently of the policy (rollout error, residual statistics), you can ask which real data most improves the model, and you can use adaptive control ideas (RMA, DATT) to close the remaining gap online. I frame every sim2real project as MBRL with a very expensive model.

**Q19. How would you set up system identification for a new robot arriving in the fleet?**
Strong answer: Three levels from S7. Structured sysID: known rigid-body model, unknown link inertias, motor constants, joint friction (Coulomb + viscous), gear elasticity - collect excitation trajectories (persistently exciting, e.g. sums of sinusoids within joint limits), solve the linear-in-parameters least squares, validate on held-out trajectories via torque prediction error. Residual model learning: fit a small network on the residual between identified model and data for the parts the structure misses (cable drag, temperature). Online adaptation: integral/L1 terms for slow drift. Automate it as a pipeline stage with a report (parameter values with confidence intervals, validation error) that gates deployment, because a mis-identified inertia shows up downstream as tracking error that a learned policy then wrongly compensates.

**Q20. How do you evaluate a learned dynamics model before trusting it for planning or data generation?**
Strong answer: One-step prediction error is necessary but weak; the relevant metrics are multi-step open-loop rollout error over the planning horizon (compounding error, plot vs horizon), calibration of any predicted uncertainty (are the 90% intervals covering 90%?), closed-loop performance when an MPC or policy is optimized against the model and evaluated on the real system or a higher-fidelity simulator, and error stratified by state region (contact vs free space). The last is essential for deciding where to collect more data. I would also test exploitation: an optimizer will find the model's errors, so check that planned trajectories are not exploiting implausible dynamics (e.g. penetration, free energy).

**Q21. Where in the pipeline does a decision about the low-level controller leak into model performance?**
Strong answer: Everywhere. The controller defines the action space recorded during teleop (Q8, Q16); its bandwidth and lag get baked into the demonstrations; its gains determine how much of a disturbance the policy sees versus the controller absorbs; if it is retuned between collection and deployment the dataset is off-distribution without any change to the data. So I version the controller with the dataset (gains, feedforward model, sysID parameters as metadata in the zarr/dataset manifest), and evaluation runs replay the same controller build. This is the kind of stage-to-stage coupling the lecture's control basics make explicit.

---

## 6. Connection to the Agile Robots role

Facts about Agile Robots used here come only from the job description: Munich HQ, Kaufbeuren production site, 2300+ employees, mission to bridge AI and robotics with force-moment sensing plus image processing for intelligent precision assembly, and the role's data-to-model pipeline scope (collection, generation, valuation, evaluation, post-training, on-robot deployment, VLA/imitation learning). Anything more specific about their control stack is unverified and stated as an assumption.

1. **MPC vs learned policies for precision assembly.** The lecture's message is that model-based control owns what is known (rigid-body dynamics, tracking, stability, constraints) and learning owns what is not (contact, part variation, perception). For force-moment-sensing assembly that suggests the deployed system is layered: a model-based compliant tracker with feedforward at kHz rate, a learned (IL/VLA/residual) policy at tens of Hz emitting references in a well-conditioned action space, and a model-based safety filter. Interview stance: a VLA does not replace the impedance controller; it commands it. The choice of that interface must be frozen before collection (Q8, Q16, Q21).
2. **Sim2real as data generation = MBRL with an expensive model.** Real -> sim -> real (S18) is the template for the "Data Generation" responsibility: identify the robot (Q19), learn residual dynamics/perception models from real rollouts, generate synthetic data in Isaac Sim / MuJoCo, post-train, deploy. Data valuation then has a principled target: real data is valuable where it reduces the simulator's residual error in states the policy visits (Q14).
3. **Adaptive control ideas for deployment robustness.** RMA-style latent adaptation from force-torque history and integral/L1-style disturbance estimation are the mechanisms that keep a policy trained on one fleet working across gripper wear, part batches and temperature - and they define which signals must be logged at collection time (wrench history, controller state), a collection-design decision.
4. **Safety for autonomous rollouts.** CBF/model-based guards (Q15) are the enabler for scaling robot-generated data with autonomous rollouts and scripted policies, and their interventions are free curation labels.
5. **Evaluation frameworks.** The stability/ISS vocabulary gives measurable acceptance criteria for deployment: tracking error bounds under injected disturbances, steady-state force error, recovery time after perturbation. A learned-model evaluation suite (Q20) belongs beside policy success rate in CI.
6. **Coding-exercise hooks (numpy/torch only).** Implement PD + feedforward tracking on a double integrator and show the error dynamics; implement a continuous-time LQR by integrating the Riccati ODE (verified: `K = [1, sqrt3]` for the double integrator); implement residual RL's action composition and replay logic; implement a delta-dynamics fit (IRP) on a toy nonlinear system; linearize the planar drone with finite differences and check controllability.
7. **Assumption to flag in the interview** (unverified): Agile Robots' arms expose a torque- or impedance-controlled interface; if instead only position control is exposed, the compliance must be realized in the learned policy's action space (e.g. admittance from measured wrench), which changes the entire collection setup.
