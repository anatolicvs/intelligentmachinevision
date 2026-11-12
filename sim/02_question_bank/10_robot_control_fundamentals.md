# Robot Control Fundamentals

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/10_robot_control_fundamentals.md](detailed/10_robot_control_fundamentals.md).*

**How interviewers probe this area.** Expect a textbook ask (derive the Jacobian, write the PID law, explain damped least squares), then a pivot: "what happens to the learned policy above this loop if it's slower, noisier, or miscalibrated?" Derive the classical law, give failure modes with numbers, and put learning above a model-based inner loop.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q1. What is the manipulator Jacobian, and why do you need it for both IK and force control?](#q1) | Junior |
| 🔥🔥🔥 | [Q2. How does damped least squares IK work, and what does the damping term solve?](#q2) | Senior |
| 🔥🔥🔥 | [Q7. Explain PID control. What happens as you keep increasing Kp? What do Kd and Ki add?](#q7) | Junior |
| 🔥🔥🔥 | [Q10. Explain Cartesian impedance control and hybrid force/position control. Why do they matter for precision assembly?](#q10) | Senior |
| 🔥🔥🔥 | [Q14. What safety limits does a robot control stack need, and where do they live?](#q14) | Senior |
| 🔥🔥 | [Q3. Analytical vs numerical IK: what's the trade-off?](#q3) | Junior |
| 🔥🔥 | [Q6. Why use quintic time-scaling instead of linear interpolation between waypoints?](#q6) | Junior |
| 🔥🔥 | [Q8. How does Kd reduce the overshoot a high Kp causes?](#q8) | Junior |
| 🔥🔥 | [Q9. When do you need a non-zero Ki, and what is integral windup?](#q9) | Junior |
| 🔥🔥 | [Q11. Position control vs torque control, and how does that interact with control frequency?](#q11) | Senior |
| 🔥🔥 | [Q12. Why express observations in the robot base frame, and how do you transform rotations correctly?](#q12) | Senior |
| 🔥🔥 | [Q13. MPC vs a learned policy: when would you use which, and how would you combine them?](#q13) | Senior |
| 🔥🔥 | [Q15. A motor gets swapped for an uncalibrated one. What breaks, and what do you do?](#q15) | Senior |
| 🔥🔥 | [Q16. How do motion planners work? A* vs RRT vs trajectory optimization?](#q16) | Junior |
| 🔥🔥 | [Q17. What is ROS 2, and how have you used it?](#q17) | Junior |
| 🔥 | [Q4. What does hw2's simple IK solver miss compared to a production solver?](#q4) | Senior |
| 🔥 | [Q5. If you widen the target trajectory or increase IK's step size dt, what breaks?](#q5) | Junior |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q1"></a>

### Q1. What is the manipulator Jacobian, and why do you need it for both IK and force control?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Robotics FAQ lists

> [!TIP]
> **30-second answer.** The Jacobian J(q) maps joint velocities to end-effector velocity: ẋ = J·q̇. For IK you invert that relationship to find joint moves that reduce a task-space error. Transposed, it maps a desired end-effector force to joint torques: τ = Jᵀ·F. One matrix connects "where do my joints go" and "what torque makes me feel this force".

> [!NOTE]
> **Picture it.** A gear table: how much each joint's turn moves the hand, and in reverse, how hard each joint must push to press with the hand.

**Key points**

- 6×n: top rows linear velocity, bottom rows angular.
- 7-DoF arm (Diana 7, FR3): 6×7, one-dimensional null space.
- τ = JᵀF follows from virtual work: τᵀq̇ = Fᵀẋ.
- Rank drop = singularity.

**Formula**

```text
ẋ = J(q)·q̇      τ = J(q)ᵀ·F
```

> [!CAUTION]
> **Don't say:** Can't state J's dimensions or derive τ = JᵀF.

---

<a id="q2"></a>

### Q2. How does damped least squares IK work, and what does the damping term solve?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Robotics FAQ lists

> [!TIP]
> **30-second answer.** Near a singularity JJᵀ is almost non-invertible, so the plain pseudoinverse turns a tiny error into huge joint velocities. Damped least squares adds λ²I before inverting, which trades a little tracking accuracy for bounded, safe joint motion everywhere.

> [!NOTE]
> **Picture it.** Power steering with a limiter: near the extreme, it refuses to spin the wheel wildly for a tiny correction.

**Key points**

- SVD view: gain becomes σ/(σ² + λ²), capped at 1/(2λ).
- Solve the linear system with `np.linalg.solve`, don't invert.
- λ too big: sluggish everywhere; too small: unstable near singularities.
- Singularities: wrist axes aligned, elbow fully stretched, wrist over shoulder.

**Formula**

```text
q̇ = Jᵀ(JJᵀ + λ²I)⁻¹·e
```

> [!CAUTION]
> **Don't say:** "Add a small number to the diagonal" with no link to conditioning.

---

<a id="q7"></a>

### Q7. Explain PID control. What happens as you keep increasing Kp? What do Kd and Ki add?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Robotics FAQ lists

> [!TIP]
> **30-second answer.** PID computes the command from the error (P), its accumulated sum (I), and its rate of change (D). Raising Kp makes the response faster with less steady-state error, but lowers damping, so it overshoots, oscillates, and eventually goes unstable. Kd adds braking to restore damping but amplifies sensor noise. Ki removes a persistent offset (like gravity) but adds lag and windup.

> [!NOTE]
> **Picture it.** Steering a boat: P turns toward the target, D eases off as you swing in, I corrects for a steady current pushing you sideways.

**Key points**

- Closed-loop (feedback) vs open-loop: feedback corrects disturbances, open-loop just plays commands.
- Tuning order: Kp for speed, then Kd to remove ringing, then Ki only if there's a persistent offset.
- hw2 defaults: Kp = 150, Ki = 0, Kd = 0.01.

**Formula**

```text
u = Kp·e + Ki·∫e dt + Kd·ė      ω_n = √(Kp/m),  ζ = (b + Kd)/(2√(Kp·m))
```

> [!CAUTION]
> **Don't say:** "Higher Kp is always better" or "always use all three terms".

![Two nested loops: learned outer, model-based inner](diagrams/loops.svg)

*The learned policy updates targets slowly from camera images. The impedance/PID controller closes a fast loop on joint angles and torques every millisecond, so disturbances between policy updates are handled, and safety doesn't depend on the network.*

---

<a id="q10"></a>

### Q10. Explain Cartesian impedance control and hybrid force/position control. Why do they matter for precision assembly?

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** Impedance control makes the arm act like a programmable spring-damper around a target pose. Stiff along the insertion axis so it pushes in, soft sideways so the peg slides into the hole. Hybrid control position-controls some directions and force-controls others. Vision gets to ~0.5-1 mm; assembly needs 0.01-0.1 mm; compliant contact closes that gap.

> [!NOTE]
> **Picture it.** Threading a key: you push forward firmly but let your wrist wiggle until it finds the slot.

**Key points**

- External torque τ_ext = τ_measured − τ_model feeds collision detection at 1 kHz.
- Impedance: position error → force. Admittance: force → position (for stiff, high-gear robots).
- Architecture: learned policy at 10-50 Hz commands targets/stiffness; impedance loop at 1 kHz below it.

**Formula**

```text
τ = Jᵀ[ K(x_d − x) − D·ẋ ] + g(q) + C(q, q̇)q̇
```

> [!CAUTION]
> **Don't say:** Confusing impedance control with pure force control, or not explaining why vision isn't enough.

---

<a id="q14"></a>

### Q14. What safety limits does a robot control stack need, and where do they live?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Robotics FAQ lists

> [!TIP]
> **30-second answer.** Several independent layers, so no single bug hurts anyone. Firmware joint position/velocity/torque limits. Force limits and compliance in the controller. Collision detection from torque residuals at ~1 kHz. Smooth, limited trajectories. Then action clipping for the policy and constraint-violation checks in evaluation. Never let a network's output be the final authority.

> [!NOTE]
> **Picture it.** A car has seatbelts, airbags, ABS, and brakes. None assumes the driver is perfect.

**Key points**

- Enforce hard limits below the policy, where no upstream output can override them.
- Track near-limit frequency as a leading indicator before deploying.
- ISO 10218 / TS 15066 are the collaborative-robot safety standards to name.

> [!CAUTION]
> **Don't say:** "The policy is trained to avoid bad states."

![Safety layers between a policy and the robot](diagrams/safety.svg)

*Commands flow down through independent layers; each catches a failure the one above it missed. The policy is the least trusted part, and the last layer lives in hardware, outside software.*

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q3"></a>

### Q3. Analytical vs numerical IK: what's the trade-off?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Analytical IK solves the geometry in closed form: every solution, constant time, no local minima, but it's specific to one arm design and awkward for redundant arms. Numerical IK iterates with the Jacobian: works on any robot, handles redundancy and extra objectives, but can be slow, stuck, or fail near singularities.

> [!NOTE]
> **Picture it.** A formula you memorized for one exact triangle vs a method that works for any shape but takes a few tries.

**Key points**

- Hot paths called millions of times (data generation): analytical.
- Multi-embodiment prototyping, orientation + collision objectives: numerical (mink, pinocchio).
- Many products ship both: analytical first, numerical fallback.

> [!CAUTION]
> **Don't say:** "Numerical is just worse."

---

<a id="q6"></a>

### Q6. Why use quintic time-scaling instead of linear interpolation between waypoints?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Linear interpolation jumps from zero to full velocity instantly, which a motor can't do and which causes torque spikes and vibration (the D-term amplifies it). A quintic polynomial starts and ends with zero velocity and zero acceleration, giving a smooth S-curve.

> [!NOTE]
> **Picture it.** Easing a car into motion and to a stop, instead of teleporting to 50 km/h.

**Key points**

- s(τ) = 10τ³ − 15τ⁴ + 6τ⁵, τ ∈ [0,1].
- Velocity 30τ²(1−τ)² peaks at τ = 0.5.
- Want continuous jerk too? Use a 7th-order polynomial.

**Formula**

```text
s(τ) = 10τ³ − 15τ⁴ + 6τ⁵
```

> [!CAUTION]
> **Don't say:** Can't explain why velocity/acceleration boundary conditions matter physically.

---

<a id="q8"></a>

### Q8. How does Kd reduce the overshoot a high Kp causes?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** As the arm rushes toward the target the error shrinks fast, so the D-term produces a braking torque before P overshoots. It raises the effective damping ratio. Too much Kd amplifies noise into jittery torque, which is why it's usually small; filter the derivative or use a velocity sensor.

> [!NOTE]
> **Picture it.** Braking before the stop sign instead of after it.

**Key points**

- Critical damping: Kd = 2√(Kp·m) − b.
- Same role as the damping matrix D in impedance control.

> [!CAUTION]
> **Don't say:** "Kd just slows the response" with no noise caveat.

---

<a id="q9"></a>

### Q9. When do you need a non-zero Ki, and what is integral windup?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** When a constant disturbance, like gravity or friction, leaves a steady-state error that P can't remove on its own. The integral keeps growing until it supplies that torque. Windup: if the actuator saturates or the arm is blocked, the integral keeps growing and causes a big overshoot once released. Fix with clamping or conditional integration.

> [!NOTE]
> **Picture it.** A running tab: good for paying off a steady debt, dangerous if it keeps growing while you can't pay.

**Key points**

- Gravity compensation g(q) is feedforward from a model; Ki is reactive and model-free.
- Steady state with P only: e_ss = τ_load / Kp.

> [!CAUTION]
> **Don't say:** Not knowing what windup is.

---

<a id="q11"></a>

### Q11. Position control vs torque control, and how does that interact with control frequency?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** With position control, a low-level servo turns your target into torque. With torque control you own the whole feedback law: full authority (needed for impedance/force control), full stability burden. Real stacks run a slow policy (10-50 Hz) over a fast inner loop (100 Hz-1 kHz). Whatever the policy outputs must stay valid until its next update.

> [!NOTE]
> **Picture it.** A GPS gives turns every few seconds; your hands correct the wheel continuously in between.

**Key points**

- hw2: policy 10 Hz, physics 500 Hz, decimation 50.
- Decimation too high → stale target during fast contact transients.
- For chunked policies: H·Δt ≥ inference time.

> [!CAUTION]
> **Don't say:** Can't state the frequency stack.

---

<a id="q12"></a>

### Q12. Why express observations in the robot base frame, and how do you transform rotations correctly?

**🔥🔥 Common** · Senior · Reported: Figure, 1X, BD guides

> [!TIP]
> **30-second answer.** World-frame observations make the policy memorize where the robot is mounted. Base-frame observations are the same wherever the cell puts the arm, which helps multi-station deployment and sim-to-real. Position: rotate and translate into the base frame. Orientation: left-multiply by the inverse base quaternion, then renormalize.

> [!NOTE]
> **Picture it.** "The cup is 30 cm in front of me" works in any kitchen; GPS coordinates only work in one.

**Key points**

- p_base = R_baseᵀ(p_w − p_base_w).
- q_ee_base = q_base⁻¹ ⊗ q_ee_w. Order matters: quaternion multiplication doesn't commute.
- q and −q are the same rotation; pick a sign convention.

**Formula**

```text
p_b = Rᵀ(p_w − t)      q_b = q_base* ⊗ q_w
```

> [!CAUTION]
> **Don't say:** Getting the multiplication order wrong or forgetting to renormalize.

---

<a id="q13"></a>

### Q13. MPC vs a learned policy: when would you use which, and how would you combine them?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** MPC plans a short horizon with a model every tick and executes only the first action, so it handles constraints and corrects errors naturally, but it needs a good model and can be slow. Learned policies capture hard-to-model dynamics and run in one forward pass, with no built-in guarantees. Combine them: model-based inner loop for safety and precision, learned outer loop for goals and strategy.

> [!NOTE]
> **Picture it.** Chess: think a few moves ahead every turn (MPC) vs play by intuition (policy). The best players do both.

**Key points**

- A good terminal value V (maybe learned) lets MPC use a shorter horizon.
- Sampling MPC (MPPI/CEM): GPU-parallel, e.g. 8192 samples, H = 40, ~80 Hz.
- LQR / iLQR: linear in horizon, no easy constraints.

**Formula**

```text
min Σ c(x_t, u_t) + V(x_{t+H})   s.t. x_{t+1} = f(x_t, u_t)
```

> [!CAUTION]
> **Don't say:** Treating MPC and learning as mutually exclusive.

---

<a id="q15"></a>

### Q15. A motor gets swapped for an uncalibrated one. What breaks, and what do you do?

**🔥🔥 Common** · Senior · Reported: Figure AI · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Joint zero offsets, gear or torque constants, and friction may change. The same commanded action now produces different motion, so the policy sees data drift, IK and forward kinematics are off, and torque-based collision detection can false-trigger. Recalibrate (zero offset, torque constant), re-identify friction, re-run a replay check against logged trajectories, and version the hardware change in episode metadata.

> [!NOTE]
> **Picture it.** Replacing a piano key: if it's not tuned, every song you play is slightly wrong.

**Key points**

- Tag episodes with hardware/firmware version so regressions can be traced.
- Quick check: replay a known trajectory and compare tracking error.
- Talk to the hardware team before collecting more data.

> [!CAUTION]
> **Don't say:** Only retraining the model.

---

<a id="q16"></a>

### Q16. How do motion planners work? A* vs RRT vs trajectory optimization?

**🔥🔥 Common** · Junior · Reported: Robotics FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** A* searches a grid or graph with a heuristic and is optimal if the heuristic never overestimates; good in low dimensions. RRT/RRT* sample random configurations and grow a tree; good for high-dimensional arms, but paths are jagged and need smoothing. Trajectory optimization (CHOMP, TrajOpt) refines a path to be smooth and collision-free and can get stuck in local minima.

> [!NOTE]
> **Picture it.** A*: a map app with good street data. RRT: exploring a forest by trying random paths and keeping the ones that work.

**Key points**

- Configuration space: plan in joint space, where obstacles become complex shapes.
- RRT* is asymptotically optimal; RRT-Connect grows from both ends.
- MoveIt wraps these (OMPL) for ROS arms.

> [!CAUTION]
> **Don't say:** Using grid A* for a 7-DoF arm.

---

<a id="q17"></a>

### Q17. What is ROS 2, and how have you used it?

**🔥🔥 Common** · Junior · Reported: Robotics FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** ROS 2 is middleware: processes (nodes) talk through topics (publish/subscribe), services (request/response), and actions (long-running goals with feedback), over DDS. It gives drivers, TF coordinate frames, bag recording, and tools like RViz and MoveIt. For real-time control loops you keep the hard 1 kHz loop outside ROS or use real-time executors.

> [!NOTE]
> **Picture it.** A shared radio system where each device broadcasts on its own channel and anyone can tune in.

**Key points**

- QoS settings (reliable vs best-effort) matter for camera streams.
- rosbag2 records to MCAP by default since Iron.
- Isaac ROS / NITROS for GPU-accelerated pipelines on Jetson.

> [!CAUTION]
> **Don't say:** Being vague: name topics, TF, and how you recorded and replayed data.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q4"></a>

### Q4. What does hw2's simple IK solver miss compared to a production solver?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** It ignores orientation, doesn't enforce joint limits (only clips velocity), has no collision avoidance, resolves redundancy implicitly, and cold-starts every call. Production solvers solve a small QP every tick with position, velocity, and collision constraints and warm-start from the last solution.

> [!NOTE]
> **Picture it.** A sketch vs an engineering drawing: same idea, missing the constraints that keep it buildable.

**Key points**

- Risk for data pipelines: IK-generated demos can silently violate joint limits or self-collide.
- Add orientation: rotation error via quaternion log, stacked into a 6D error.

> [!CAUTION]
> **Don't say:** Claiming the homework solver is production-ready.

---

<a id="q5"></a>

### Q5. If you widen the target trajectory or increase IK's step size dt, what breaks?

**🔥 Deep cut** · Junior

> [!TIP]
> **30-second answer.** Wider targets may leave the reachable workspace (no solution) or approach full extension, a singularity. A larger dt converges faster when the linear approximation holds but can overshoot and oscillate where it doesn't. A smaller dt is stable but may not converge in the iteration budget. It's exactly a learning-rate trade-off.

> [!NOTE]
> **Picture it.** Taking bigger strides in the dark: faster, until you step past the edge.

**Key points**

- DLS IK is Gauss-Newton on ‖f(q) − x*‖².
- Error plateau near max_iters signals unreachable or singular, not slow.

> [!CAUTION]
> **Don't say:** "It just gets slower."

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

- `/data/dust/user/oezkanay/src/ethz-course-2026/robot_control_mdps/README.md`
- `/data/dust/user/oezkanay/src/ethz-course-2026/robot_control_mdps/exercises/ex1.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/robot_control_mdps/exercises/ex2.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/robot_control_mdps/exercises/ex3.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/robot_control_mdps/scripts/inverse_kinematics.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/robot_control_mdps/scripts/quintic_splines.py`
- `/data/dust/user/oezkanay/src/ethz-course-2026/robot_control_mdps/scripts/utils.py`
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
