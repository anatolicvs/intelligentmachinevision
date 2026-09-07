# Robot Control Fundamentals

## How interviewers probe this area

Control questions rarely stand alone — they filter for systems thinking. Expect an interviewer to open with a textbook ask (derive the Jacobian, write the PID law, explain damped least squares) then pivot to "what happens to the learned policy above this loop if it's 10x slower / noisier / miscalibrated?" This mirrors the JD's "systems-level thinking" pillar and the shape of ETH hw2 (`/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps`), which chains IK → quintic trajectory → PID → MuJoCo physics → an RL policy at 10 Hz over 500 Hz physics. A strong candidate derives the classical law, states failure modes with numbers (singularities, overshoot, steady-state error), and explains where a learned component should sit relative to it — inner loop model-based, outer loop learned — precisely Agile Robots' own architecture (force-moment sensing + image processing feeding Cartesian impedance control, per the company notes).

---

### Q1. Derive the manipulator Jacobian and explain why we need it for both control and IK.

**What is being probed:** Whether the candidate understands the joint-space/task-space linear map, not "Jacobian = magic IK matrix."

**Strong answer:** Forward kinematics `x = f(q)` gives end-effector pose from joints `q ∈ R^n`. Differentiating, `ẋ = J(q)q̇`, `J = ∂f/∂q ∈ R^{6×n}` — top three rows map to linear velocity, bottom three to angular. This is exactly what MuJoCo's `mj_jacSite` returns as `jacp`/`jacr`, stacked in hw2's `ik_track` as `J = np.vstack([jacp, jacr])` (`exercises/ex1.py`).

Two uses follow from one object. First, differential IK: `f` is nonlinear and rarely invertible in closed form for redundant arms, so we linearize and solve `qdot ≈ J⁺(x_target − x)`, then integrate. Second, force mapping via virtual work: `τ = J(q)ᵀF` — exactly the term in Agile's Cartesian impedance law `τ = Jᵀ[K(x_d−x) − Dẋ] + g(q) + C(q,q̇)q̇`, converting a task-space spring-damper force into joint torques. Same matrix bridges "where do my joints go" and "what torque do I apply to feel a force," which is why torque sensing and Cartesian control are architecturally coupled in a DLR/Franka-style arm.

**Follow-ups:**
- *Is J square?* Only for a 6-DoF non-redundant arm; a 7-DoF arm (Diana 7, FR3) has a 6×7 J with a 1-D null space. hw2's SO-101/SO-100 arm is not an example of this — it has 5 arm joints plus a 1-DoF gripper (`so_arm100_torque.xml`: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw; `action_space = Box(shape=(6,))` in `so100_tracking_env.py`), so its arm Jacobian is 6×5 — non-redundant, no null space.
- *Geometric vs analytical Jacobian?* Geometric maps to angular velocity directly; analytical maps to the derivative of a specific orientation parameterization (Euler angles), introducing representation singularities.

**Red flags:** Can't state J's dimensions; confuses J with the mass matrix; can't derive `τ = Jᵀ F` when asked how force control relates to IK's matrix.

**Teach yourself:** `ẋ = J(q)q̇` is J's definition as the local linearization of `f`. Its rank determines instantaneously reachable directions — rank-deficiency is a singularity (Q2). Virtual work: `τᵀq̇ = Fᵀẋ = FᵀJq̇` for all `q̇` ⟹ `τ = Jᵀ F`.

**Difficulty:** junior/senior boundary.

---

### Q2. Walk me through damped least squares IK — what problem does the damping term actually solve?

**What is being probed:** hw2 exercise 1's centerpiece; whether the candidate understands *why* the plain pseudoinverse fails, not just recites the formula.

**Strong answer:** Plain numerical IK: `qdot = J⁺·err`, `J⁺ = Jᵀ(JJᵀ)⁻¹`. Near a singular configuration `JJᵀ` becomes ill-conditioned (smallest singular value → 0) and `J⁺` blows up — a tiny task error yields a huge joint-velocity command. DLS (Levenberg–Marquardt) regularizes: `min_qdot ||J·qdot − err||² + λ²||qdot||²`, closed form `qdot = Jᵀ(JJᵀ + λ²I)⁻¹·err`. `λ²I` keeps the solve invertible at rank deficiency, trading exact tracking for boundedness.

hw2's `ik_track` implements this: forward kinematics via `mj_kinematics`, `err_pos = target − site.xpos`, break at `‖err_pos‖<1e-3`, `J` from `mj_jacSite`, solve `(JJᵀ + damping·I)x = weighted_err` via `np.linalg.solve` (not `inv` — more stable and cheaper, especially exactly where near-singular `J` needs it most), `qdot = Jᵀx`, clipped to `[-2,2]`, integrated `qpos += qdot·dt`.

Systems consequence: any teleop or Cartesian-action policy routed through DLS IK inherits this damping bias as a small, configuration-dependent tracking-error floor — relevant when setting success-rate tolerances for downstream evaluation.

**Follow-ups:**
- *λ too large/small?* Too large → sluggish, biased even far from singularities; too small → reverts to unstable pseudoinverse near them.
- *Name a singularity for a 6-DoF arm.* Wrist (axes 4,6 aligned), shoulder (wrist center over shoulder axis), elbow fully extended.

**Red flags:** "I add a small number to the diagonal" with no link to `JJᵀ` conditioning; doesn't know what a kinematic singularity physically is; suggests more iterations to fix divergence near a singularity.

**Teach yourself:** SVD view: `J=UΣVᵀ`, `J⁺=VΣ⁺Uᵀ`, `Σ⁺_{ii}=1/σ_i → ∞` as `σ_i→0`. DLS instead uses `σ_i/(σ_i²+λ²)`, bounded by `1/(2λ)` — the whole trick in one line.

**Difficulty:** senior.

---

### Q3. Analytical vs. numerical IK — what's the trade-off?

**What is being probed:** hw2 ex.1 theoretical Q3 verbatim — reasoning about a design choice, not reciting pros/cons.

**Strong answer:** Analytical IK (e.g. Pieper's solution for a spherical-wrist 6-DoF arm) computes *all* solutions algebraically, in constant time, no local minima. Cost: arm-specific, needs re-derivation per kinematic structure, and doesn't generalize cleanly to redundant (7+ DoF) arms without an explicit null-space rule.

Numerical IK (DLS, as in hw2) is general — works for any URDF/MJCF chain, handles redundancy and multiple objectives (position + orientation + collision, as weighted/prioritized terms) naturally. Cost: iterative, no convergence guarantee, can hit local minima or fail near singularities or unreachable targets, slower per query.

For a data pipeline: high-throughput procedural generation (real-to-sim-to-real) favors a one-time analytical investment since you'll call it millions of times; multi-embodiment prototyping or orientation+collision needs favors a numerical solver (`mink`, `pinocchio`, both in the hw2 README). Production teams often ship both — analytical on the hot path, numerical as fallback.

**Follow-ups:**
- *7-DoF arm change the pick?* Redundancy favors numerical solvers — the null-space projector `(I−J⁺J)` gives a natural secondary-objective handle without re-deriving geometry.

**Red flags:** "Numerical IK is just worse" with no redundancy/generality trade-off named.

**Teach yourself:** Analytical solves `f(q)=x_target` symbolically via arm-specific geometry. Numerical linearizes and iterates: `q_{k+1}=q_k+J⁺(q_k)(x_target−f(q_k))·dt`.

**Difficulty:** junior/senior.

---

### Q4. What are the limits of hw2's simple IK solver versus a state-of-the-art one?

**What is being probed:** hw2 ex.1 theoretical Q4 — can the candidate audit their own code against production tooling?

**Strong answer:** hw2's `ik_track` (1) ignores orientation entirely — weighted error is `[pos_gain·err_pos, 0]`; (2) has no joint-limit awareness — `qpos` integrates freely, only `qdot` is clipped in velocity space, so it can reach infeasible or self-colliding configurations; a real solver enforces limits as QP inequality constraints; (3) has no collision avoidance; (4) resolves redundancy implicitly rather than via explicit secondary objectives (e.g. elbow clearance, the reason for the 7th DoF); (5) cold-starts every call rather than warm-starting from the previous solution, so it needs up to 2000 iterations instead of 1–2.

Systems consequence: if this class of solver is used to generate IK-derived joint-space demonstrations from Cartesian keypoints (e.g. retargeted human trajectories), undetected joint-limit violations or self-collisions silently degrade downstream training data — the "what breaks in the data we generate" question this role should proactively ask.

**Follow-ups:**
- *Add orientation tracking?* Compute a rotation error (quaternion log map, or skew-symmetric part of `R_d Rᵀ`), stack into the 6-D weighted error with `rot_gain` — currently zeroed in hw2's TODO.
- *Add joint limits?* Clip `qpos` post-integration (crude), or pose the DLS step as a box-constrained QP.

**Red flags:** Claims hw2's solver "already does everything real solvers do."

**Teach yourself:** Production task-space IK is typically a per-tick QP: `min ‖Jqdot−err‖² + reg` s.t. position/velocity/torque limits and collision constraints — DLS is the unconstrained special case.

**Difficulty:** senior.

---

### Q5. Widening the Lemniscate keypoints, or changing IK's `dt` — what breaks?

**What is being probed:** hw2 ex.1 theoretical Q1–2 combined; connects a data-generation parameter to a specific control failure mode.

**Strong answer:** Increasing scale `a` increases required reach: the target may leave the reachable workspace (no solution — hits `max_iters`, prints the warning), or approach the workspace boundary near full extension — an elbow/wrist singularity, where `J` is near rank-deficient and, without well-tuned damping, DLS either destabilizes or stalls within budget.

`dt` sets the integration step size for `qpos += qdot·dt` (this solver only teleports `qpos`, no physics stepped, per the README). Larger `dt` converges faster when the local linearization holds but risks overshoot — since `J` is only a local linear approximation, a large step can exit its valid region, causing oscillation especially near the lemniscate's high-curvature self-crossing. Smaller `dt` is always locally stable but may not converge within `max_iters` for large initial errors — a direct learning-rate analogy, since DLS iteration is structurally a Gauss-Newton step.

**Follow-ups:**
- *Detect unreachable vs. slow-to-converge?* Track error norm across iterations; a plateau above threshold near `max_iters` (rather than monotone decrease) signals unreachable/singular.

**Red flags:** "It just gets slower" with no workspace-boundary/singularity/linearization-validity explanation.

**Teach yourself:** DLS IK is Gauss-Newton on `min_q ‖f(q)−x_target‖²`; `dt` is the step size on `qpos += qdot·dt`. Too large overshoots the linear model's valid region; too small under-converges within budget — same as a learning-rate trade-off.

**Difficulty:** junior.

---

### Q6. Explain quintic time-scaling — why not just linearly interpolate waypoints?

**What is being probed:** hw2 ex.2's core implementation; understanding *why* smoothness matters physically.

**Strong answer:** Linear interpolation is position-continuous but has *discontinuous velocity* at segment boundaries — an instantaneous jump from zero to constant velocity, impossible for a real actuator and a source of vibration/torque spikes under torque control. Quintic (5th-order) time scaling imposes six boundary conditions — `s(0)=0, s(1)=1, ṡ(0)=ṡ(1)=0, s̈(0)=s̈(1)=0` — solved by a degree-5 polynomial, `s(τ)=10τ³−15τ⁴+6τ⁵` for `τ∈[0,1]`: an S-curve at rest (zero velocity and acceleration) at both endpoints.

hw2's `generate_quintic_spline_waypoints(start, end, num_points)` (`exercises/ex2.py`) samples `num_points` linear `s∈[0,1]`, maps each through the polynomial to `f_s`, and interpolates `start + (end−start)*f_s`. Fed through IK then PID, this produces a smoother commanded trajectory than linear interpolation, directly cutting torque spikes at PID's D-term, since D amplifies any velocity discontinuity in the reference.

**Follow-ups:**
- *Want continuous jerk too?* Use a 7th-order polynomial with jerk boundary conditions — common for human-comfort/cobot trajectories.
- *Use this for a reactive controller?* No — it's offline waypoint shaping for a known start/goal; dynamic/contact settings need online replanning or MPC-style receding horizon instead.

**Red flags:** Can't explain why velocity/acceleration boundary conditions matter physically (jerk, vibration, actuator saturation).

**Teach yourself:** Solving the six boundary conditions for `s(τ)=a₀+…+a₅τ⁵` gives `s(τ)=10τ³−15τ⁴+6τ⁵`; `ṡ(τ)=30τ²(1−τ)²` is a bell curve peaking at `τ=0.5`, confirming zero endpoint velocity.

**Difficulty:** junior/senior.

---

### Q7. Keep increasing Kp — what happens and why?

**What is being probed:** hw2 ex.2 theoretical Q1 — fundamental gain intuition.

**Strong answer:** `u_P=Kp·e` — higher `Kp` gives faster response and lower steady-state error under a static load. But the closed-loop natural frequency rises while the damping ratio (for fixed physical damping) falls: the system starts to overshoot, then oscillate with sustained or growing amplitude, and eventually a discrete-time loop can go unstable — especially relevant when `data.ctrl[:]` is applied directly as torque every physics step, as in hw2's torque-actuated MJCF. Physically: a small error produces enough torque to fling the joint past the target, and correcting that overshoot flings it back the other way.

hw2's tuned defaults (`Kp=150, Ki=0, Kd=0.01`) balance responsive tracking against the SO-101's inertia/gravity load without inducing oscillation, given the small damping present. The systems point: if a learned policy outputs joint-position targets tracked by PID underneath, `Kp/Kd` sets the effective "reachability" of commanded positions and directly shapes the sim-to-real gap — PD/impedance gain mismatch is one of the explicit domain-randomization ranges in the sim2real notes.

**Follow-ups:**
- *P-only control with a gravity load?* Nonzero steady-state error — `u=Kp·e` needs `e≠0` at equilibrium to counter a constant disturbance, absent explicit gravity compensation.
- *Diagnose "Kp too high" from a tracking-error plot?* Growing/sustained oscillation around setpoint, or fast rise time with overshoot before settling.

**Red flags:** "Higher Kp is always better" with no overshoot/instability mention.

**Teach yourself:** For `m ẍ + b ẋ = u`, PD control gives `m ẍ + (b+Kd) ẋ + Kp x = Kp x_d` — `ω_n=√(Kp/m)`, `ζ=(b+Kd)/(2√(Kp·m))`. Raising `Kp` alone raises `ω_n` but lowers `ζ` unless `Kd` compensates.

**Difficulty:** junior.

---

### Q8. How does Kd mitigate the overshoot from a high Kp?

**What is being probed:** hw2 ex.2 theoretical Q2 — the P/D interaction, not each term in isolation.

**Strong answer:** `u_D=Kd·ė` (hw2: discrete `(e_t−e_{t-1})/timestep`) adds torque proportional to how fast error is *changing*. As the arm approaches under high `Kp`, error shrinks fast (large negative `ė`), so D produces a braking torque before P's restoring torque causes overshoot. From Q7's model, `Kd` directly raises the effective damping (`ζ∝(b+Kd)`), restoring a well-damped response.

Trade-off: `Kd` differentiates a possibly noisy error signal, so too-high `Kd` injects high-frequency noise into torque — why hw2's default `Kd=0.01` is tiny relative to `Kp=150` (mostly trimming residual overshoot, not doing heavy lifting). Standard tuning order: set `Kp` for responsiveness first, then add just enough `Kd` to remove ringing without amplifying noise into torque chatter — the same order applies to a Cartesian impedance controller's `(K,D)` pair.

**Follow-ups:**
- *Noisy error signal (e.g. vision-based pose)?* Low-pass filter `ė`, or use a direct velocity sensor instead of finite-differencing.
- *Same physical quantity as impedance damping D?* Conceptually yes — both add velocity-proportional restoring force; `Kd` in joint space, `D` in task space via `JᵀDẋ`.

**Red flags:** "Kd just slows the response" with no noise-amplification caveat.

**Teach yourself:** Critical damping (`ζ=1`, fastest, no overshoot): `Kd = 2√(Kp·m) − b`. A starting point; real tuning also accounts for noise, saturation, and discretization the continuous formula ignores.

**Difficulty:** junior.

---

### Q9. When do you actually need non-zero Ki?

**What is being probed:** hw2 ex.2 theoretical Q3 — *when*, not "always use all three terms."

**Strong answer:** `Ki` is needed for a persistent disturbance P/D can't fully cancel, leaving steady-state error. Canonical case: gravity — without compensation, holding position against gravity needs nonzero torque, but `u=Kp·e=0` at `e=0`, so the arm settles at a small permanent offset that produces just enough P-torque to counter gravity. `u_I=Ki·Σe·dt` accumulates any persistent error until it alone supplies the needed torque, at which point the integral stops growing (equilibrium).

hw2 defaults `Ki=0` because the residual steady-state error is apparently small enough given `Kp=150` and the ~5e-3 tracking tolerance, and because integral action has costs: added phase lag that can destabilize a marginal loop, and *integral windup* — if the arm is blocked/saturated, the accumulator grows unbounded, causing large overshoot once unblocked, absent anti-windup clamping. Turn `Ki` on for a known persistent bias: holding a heavy payload against gravity, Coulomb-friction offset, or an assembly task requiring zero-drift dwell at a target.

**Follow-ups:**
- *Integral windup, and the fix?* Accumulator grows unbounded while output is saturated, causing post-saturation overshoot; fix with clamping, back-calculation, or conditional integration.
- *Ki equivalent to gravity compensation g(q)?* No — `g(q)` feedforward cancels the known analytic torque directly, no error needed; `Ki` is reactive and model-free, nulling *any* persistent disturbance.

**Red flags:** "Always use nonzero Ki"; doesn't know what windup is.

**Teach yourself:** At steady state `ė=0`; with a constant load `τ_load`, equilibrium needs `Kp·e_ss + Ki·∫e = τ_load`. With `Ki=0`, `e_ss=τ_load/Kp` persists forever; with `Ki>0`, the integral eventually supplies `τ_load` alone, letting `e_ss→0`.

**Difficulty:** junior/senior.

---

### Q10. Explain Cartesian impedance control and hybrid force/position control — why do they matter for precision assembly?

**What is being probed:** The most job-relevant question here — connects classical control to Agile Robots' core pitch (force-moment sensing + image processing).

**Strong answer:** Vision localizes parts to ~0.5–1 mm; precision assembly (connectors, bearings, PCB components) needs 0.01–0.1 mm — a gap closed *by contact*, not better cameras. Joint-torque sensors let the robot estimate the external wrench and comply rather than fight it, turning contact into an alignment resource. Cartesian impedance control: `τ = Jᵀ[K(x_d−x) − Dẋ] + g(q) + C(q,q̇)q̇` — the arm behaves like a programmable spring-damper in task space, `K` set anisotropically (stiff along the insertion axis so the peg makes progress, soft laterally so it "finds" the hole under pose or CAD-tolerance error). `g(q)` and `C(q,q̇)q̇` (gravity/Coriolis compensation) keep the law exact rather than dynamics-biased.

Hybrid force/position control splits task-space directions via selection matrix `S`: position-control laterally, force-control the insertion push to a target contact force (~0.5 N closed-loop accuracy — enough to feel a connector snap). `τ_ext = τ_measured − τ_model` (or a momentum observer) doubles as force-control feedback and 1 kHz collision detection.

For a learning pipeline this is architectural: force is a first-class input modality and label (log 1 kHz wrench alongside images/actions; condition policies on wrench history; include force limits in evaluation, not just success rate). It also fixes where learning belongs: keep the impedance/force loop model-based at kHz for safety and precision; put learned components above it commanding pose/wrench targets or gain schedules at 10–50 Hz — the CAJun-style layering in the sim2real notes.

**Follow-ups:**
- *Impedance vs. admittance?* Impedance: position error → force output (robot "feels" like a spring). Admittance: force error → position/velocity output — inverted causality, preferred on stiff/high-gear-ratio robots where torque control is imprecise; impedance is natural on direct-drive/torque-sensed arms.
- *Why a 7th DoF here?* 1-D null space, `q̇=J⁺ẋ+(I−J⁺J)q̇₀`, keeps the elbow clear of fixtures without disturbing task-space impedance behavior.

**Red flags:** Confuses impedance control with pure force control; can't explain why vision alone is insufficient for tight tolerances; omits gravity/Coriolis terms.

**Teach yourself:** Impedance control renders a virtual mechanical impedance `Z(s)=M_d s²+Ds+K` between commanded and actual task-space trajectory — the closed loop behaves like a mass-spring-damper around `x_d`.

**Difficulty:** senior/staff.

---

### Q11. Position control vs. torque control — how does that interact with control frequency in a deployment pipeline?

**What is being probed:** hw2's two MJCF variants (`so100_pos_ctrl.xml` vs. `so100_torque_ctrl.xml`) and the exercise-3 frequency stack.

**Strong answer:** Position control: a low-level actuator or PD servo closes an inner loop converting a commanded position to torque via its own internal gains — the higher-level policy just says "go here." Torque control: the higher-level loop is fully responsible for the commanded torque itself (hw2's `ik_track` pipeline writes explicit PID output to `data.ctrl[:]`) — full control authority, needed for impedance/force control, but full stability burden too.

hw2 ex.3 makes the frequency stack explicit: policy predicts a normalized action at **10 Hz**; env converts to joint-position targets; MuJoCo steps physics at **500 Hz** with `ctrl_decimation=50` — the target is held while physics steps 50 times before a new action. This mirrors real hardware: a high-level (learned or planned) policy runs slow because it's compute/perception-bound (10–50 Hz typical for a VLA; ~1.5 s per action-chunk denoise on Jetson AGX Thor), while a low-level position/impedance controller runs fast (100 Hz–1 kHz) to reject disturbances between updates. Consequence: whatever the high-level policy outputs must stay valid across the decimation window — `H·Δt ≥ T_inf` for chunked-action policies, else the low-level loop stalls on a stale target.

**Follow-ups:**
- *Why not run the policy at 500 Hz too?* Compute cost, no benefit if task dynamics don't require faster reaction — decimation lets the policy reason at task timescale while safety lives below it.
- *`ctrl_decimation` too high?* Held setpoint goes stale relative to fast dynamics (contact transients), causing overshoot or instability.

**Red flags:** Conflates torque control with "no feedback control" (opposite — the higher level owns the feedback law entirely); can't state the 10 Hz/500 Hz/decimation-50 numbers.

**Teach yourself:** Decimation `= f_sim/f_policy`; hw2: `500/10=50`. General pattern: fast model-based inner loop (kHz, safety-critical) holds a fixed setpoint for `decimation` steps between slower outer-loop updates.

**Difficulty:** senior.

---

### Q12. Why base-frame observations instead of raw world-frame states, and how do you handle the rotation transform correctly?

**What is being probed:** hw2 ex.3's `get_obs`; policy generalization via frame invariance plus quaternion mechanics.

**Strong answer:** MuJoCo exposes state in the world frame, but a policy trained on raw world coordinates implicitly memorizes one absolute base placement — it won't generalize to a different mount, cell layout, or randomized base pose. Expressing observations relative to the base frame (`ee_pos_base`, `ee_quat_base`, `target_pos_base`) makes the policy invariant to the robot's world placement: the same relative geometry produces the same observation regardless of where the cell places the arm — essential for multi-station deployment and sim-to-real transfer.

Concretely: `pos_base = R_base_w^T(pos_w − base_pos_w)`; for orientation, `quat_base = quat_conjugate(base_quat_w) ⊗ quat_ee_w` (hw2's `quat_mul`/`quat_conjugate` in `scripts/utils.py`), then renormalize (`quat_normalize`) — floating-point composition drifts off the unit-norm manifold. `rot_mat_to_quat` (via `mju_mat2Quat`) converts sim rotation matrices for this composition. Quaternion multiplication is non-commutative — `q_base⁻¹⊗q_ee` and `q_ee⊗q_base⁻¹` give different, generally wrong, results, a classic bug.

**Follow-ups:**
- *Why quaternions over Euler angles or a rotation matrix?* Continuous, non-singular (no gimbal lock) and more compact than a 9-element matrix, at the cost of periodic renormalization and the `q ≡ −q` double cover.
- *What else goes in the base frame for a multi-embodiment fleet?* Any Cartesian velocity, wrench, or camera-derived pose — joint velocities/torques are already frame-agnostic.

**Red flags:** Doesn't know quaternion multiplication is non-commutative; forgets renormalization; treats base-frame observations as an arbitrary detail rather than a deliberate invariance choice.

**Teach yourself:** Unit quaternion `q=(w,x,y,z)` represents a rotation; composition is the Hamilton product `q_1⊗q_2` (non-commutative); `q^{-1}=q^*=(w,-x,-y,-z)` inverts it. `q_ee_base = q_base_w^{-1} ⊗ q_ee_w`; `p_base = R(q_base_w)^T(p_w−p_base_w)`.

**Difficulty:** senior.

---

### Q13. MPC vs. a learned policy — when would you use which, and how would you combine them?

**What is being probed:** CMU L13's central topic; the classical-control-vs-learning trade-off with numbers, not platitudes.

**Strong answer:** MPC solves an `H`-step (`H≪T`) trajectory-optimization problem from the current measured state every tick — minimize stage costs plus terminal cost-to-go `V(x_{t+H})` subject to dynamics and constraints — executes only `u*_{t|t}`, and re-solves at `t+1`. This turns an open-loop plan into closed-loop feedback: model error or disturbance in the executed step is corrected at the next solve, bounding error accumulation to one step. MPC gives checkable behavior and native hard-constraint handling, and needs no training data; its weakness is needing an accurate model, and being too slow for high-dimensional, contact-rich, non-differentiable dynamics unless sampling-based (MPPI/CEM — L13 cites 8192 samples, `H=40`, ~80 Hz on a laptop GTX 1660 Ti).

Learned policies (IL/VLA, RL) excel where MPC struggles — implicit capture of hard-to-model dynamics from data, single-forward-pass inference — but behavior is only as good as training coverage and safety isn't guaranteed beyond what training data/reward encoded.

The systems answer, matching Agile Robots' architecture per the notes: layer them. Innermost loop model-based (Cartesian impedance, or short-horizon MPC, closed on F/T sensing at kHz) for safety/precision; learned component above it commanding pose/wrench targets or gain schedules at 10–50 Hz. A better terminal `V` — potentially a learned value function, e.g. from hw4's DQN/SAC — lets MPC use a shorter, cheaper horizon: a direct link between learning-role outputs and classical-control compute budget.

**Follow-ups:**
- *Concrete instance of RL on a model-based low level?* CAJun — centroidal RL plus QP-based MPC for ground reaction forces; ~20 min training, little DR needed, because the model-based low level absorbs sim-to-real gap.
- *Would you deploy end-to-end torque policies for assembly?* Treat as a research bet, not the production baseline — the low-level controller should enforce force limits regardless of network output.
- *Complexity of dense QP vs. LQR/iLQR vs. sampling MPC as horizon/state grow?* Dense QP: roughly cubic in `T` and `dim([x;u])`. LQR/iLQR/DDP (DP-structured): linear in `T`, cubic in `(n+m)`, no easy constraints. Sampling MPC: `O(N·H)` model evals, GPU-parallel, constraint/differentiability-agnostic, but sample complexity grows with `m·H`.

**Red flags:** Presents MPC and learned policies as mutually exclusive; can't explain why executing only the first MPC action matters; doesn't know what a terminal cost-to-go is.

**Teach yourself:** `min_{u_{t:t+H-1}} Σ c(x,u) + V(x_{t+H})` s.t. dynamics/constraints; execute `u*_{t|t}` only, re-solve. If `V` is the true optimal cost-to-go, any `H≥1` (even `H=1`) gives the optimal policy — why a good learned `V` shortens the needed horizon.

**Difficulty:** senior/staff.

---

### Q14. What safety limits does a robot control stack need, and where do they live?

**What is being probed:** Whether safety is treated as a first-class systems requirement, matching "own the path to reliable, automatic deployment."

**Strong answer:** Safety limits exist at multiple, deliberately redundant layers so no single failure (a policy bug, a bad IK solution, a sensor glitch) propagates into damage or injury. Joint level: position limits (hw2's `process_action` clips normalized actions into `jnt_range`), velocity and torque/current limits — ideally enforced in firmware, not just software. Task/Cartesian level: workspace bounds and force limits — the impedance/hybrid-force loop from Q10 is itself a safety mechanism, since compliance absorbs excess contact force by yielding. Collision detection via `τ_ext = τ_measured − τ_model` at up to 1 kHz reacts to unexpected contact faster than any perception system. Trajectory-generation level: quintic (or higher-order) time-scaling and velocity/acceleration limits prevent commanding infeasible motions in the first place, rather than relying on the low level to reject them after.

For a learning role specifically: safety limits must be enforced independently of what the learned policy outputs — never trust a network's output as the final authority on a safety-critical bound. This has an evaluation-pipeline implication too: force/torque and joint-limit violations should be logged and gated in the automatic evaluation/regression suite, so a regression in constraint-violation rate blocks deployment even when raw task success looks fine.

**Follow-ups:**
- *Where should limits be enforced — in the policy's action space, or below it?* Both, defense in depth — shape the action space to reduce how often limits are approached, but enforce hard limits in the lower-level controller/firmware that no upstream output can override.
- *How would you evaluate whether a checkpoint is safe to deploy, beyond success rate?* Track constraint-violation rate and near-limit frequency as a leading indicator; gate promotion on parity with the currently deployed checkpoint.

**Red flags:** Relies only on "the policy is trained to avoid bad states"; no hardware/firmware backstop mentioned.

**Teach yourself:** Defense-in-depth: (1) firmware hard limits, (2) low-level force/torque-based collision reaction (ms-scale), (3) trajectory-level smoothness/velocity/acceleration limits, (4) action-space shaping, (5) evaluation-time constraint gating before deployment. Each layer assumes the one above it can fail.

**Difficulty:** senior/staff.

---

## 60-second cheat sheet

1. `ẋ=J(q)q̇` (Jacobian: joint→task velocity); `τ=Jᵀ F` (virtual work) — same matrix drives both IK and Cartesian impedance control.
2. DLS IK: `qdot=Jᵀ(JJᵀ+λ²I)⁻¹err`, solved via `np.linalg.solve`; `λ` bounds the pseudoinverse's singular blow-up at the cost of a small tracking bias.
3. Analytical IK: closed-form, arm-specific, no local minima. Numerical IK: general, handles redundancy, iterative, may not converge — hw2's `ik_track` skips orientation and joint limits, which production solvers add.
4. Quintic time-scaling: `s(τ)=10τ³−15τ⁴+6τ⁵` gives zero velocity/acceleration at both endpoints, avoiding linear interpolation's velocity discontinuity.
5. PID: `Kp↑` → faster, lower steady-state error, but lower damping ratio → overshoot/oscillation; `Kd` restores damping but amplifies noise; `Ki` removes persistent steady-state error (e.g. gravity) but risks windup and phase lag.
6. Cartesian impedance: `τ=Jᵀ[K(x_d−x)−Dẋ]+g(q)+C(q,q̇)q̇` — programmable spring-damper; anisotropic `K` (stiff on insertion axis, soft laterally) turns contact into an alignment resource; hybrid force/position uses selection matrix `S`.
7. Vision localizes to ~0.5–1 mm; precision assembly needs 0.01–0.1 mm — the gap is closed by torque-sensed compliance, not better cameras.
8. Control stack (hw2 ex.3): policy 10 Hz → joint targets → MuJoCo physics 500 Hz, `ctrl_decimation=50`. General pattern: fast model-based inner loop (100 Hz–1 kHz), slower learned/planned outer loop (10–50 Hz), `H·Δt ≥ T_inf` for chunked-action policies.
9. Base-frame observations (`p_base=R_base_w^T(p_w−p_base_w)`, `q_ee_base=q_base_w^{-1}⊗q_ee_w`, renormalize) make a policy invariant to the robot's world placement — needed for sim-to-real transfer and multi-station deployment.
10. MPC executes only `u*_{t|t}` and re-solves every tick; LQR/iLQR is the constraint-free, DP-solvable special case with feedback gains for free; a better (possibly learned) terminal value `V` shortens the needed horizon — the pattern for this role is model-based inner loop + learned outer loop, never an unconstrained learned policy as sole safety authority.

## Sources

- `/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps/README.md`
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps/exercises/ex1.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps/exercises/ex2.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps/exercises/ex3.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps/scripts/inverse_kinematics.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps/scripts/quintic_splines.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw2_robot_control_mdps/scripts/utils.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L13_optimal_control.md` (CMU 16-831 L13, "Optimal Control," Guanya Shi, LeCAR Lab — MPC, LQR, iLQR/DDP, SQP/SCP, sampling-based MPC)
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L21_sim2real.md` (sim-to-real gap, CAJun, DR ranges, impedance-vs-MPC-vs-learning layering)
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/06_simulation_synthetic_data_sim2real.md` (RL-over-impedance-controller pattern, contact-rich manipulation)
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/01_agile_robots_company.md` §3.1 (force-moment sensing + image processing → Cartesian impedance law, hybrid force/position control, 0.5 N force accuracy, 7-axis rationale) — company facts as stated in the notes; anything about Agile Robots' actual internal controller stack beyond this is unverified.
- https://en.wikipedia.org/wiki/Lemniscate_of_Bernoulli (hw2 ex.1 reference)
- https://en.wikipedia.org/wiki/Levenberg%E2%80%93Marquardt_algorithm (hw2 ex.1 reference, DLS)
- https://github.com/stack-of-tasks/pinocchio (hw2 README, off-the-shelf IK solver)
- https://github.com/kevinzakka/mink (hw2 README, off-the-shelf IK solver)
- https://eater.net/quaternions (hw2 ex.3, quaternion background)
- https://mujoco.readthedocs.io/ (hw2 README, physics engine documentation)
