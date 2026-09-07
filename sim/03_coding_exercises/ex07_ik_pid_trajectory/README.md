# Ex07 - Inverse Kinematics, Trajectory Generation, and PID Control

## Interview framing

**What the interviewer says (paraphrased):** "Before any robot policy or teleop
data collection happens, someone has to move the arm reliably: solve for a
joint configuration that reaches a target end-effector pose, generate a
smooth trajectory to get there, and track it with a closed-loop controller
that doesn't overshoot or drift under load. I've stubbed out the pieces --
implement them."

**Time budget:** 15-25 minutes, roughly:

| Section | Time |
|---|---|
| `forward_kinematics` / `jacobian` | 3-5 min |
| `ik_dls` (damped least squares) | 5-7 min |
| `get_lemniscate_keypoint` / `build_keypoints` | 3-4 min |
| `quintic_time_scaling` / `generate_quintic_spline_waypoints` | 2-3 min |
| `pid_control` | 2-3 min |
| Reading the closed-loop demo (`simulate_second_order_pid`, provided) | 1-2 min |

**What a strong solution shows:**
- Comfort with Jacobians as the linear map between joint-space and
  task-space velocities, and *why* you damp before inverting -- numerical
  stability near singularities, not "it's what the textbook does."
- Using `np.linalg.solve` instead of forming an explicit matrix inverse --
  a correctness/robustness signal interviewers specifically look for.
- Exact PID bookkeeping: correct `dt` scaling on the I and D terms, D = 0
  with a single sample in history (no previous point to differentiate
  against).
- Systems-level framing: recognizing that IK reachability, trajectory
  smoothness, and controller gains are *coupled* -- an aggressive IK target
  or a jerky trajectory makes the PID loop's job harder no matter how well
  it's tuned, and vice versa a badly-tuned loop can make an otherwise
  reachable trajectory fail in practice.

---

## Problem statement

Implement, for a **planar 3-link revolute arm** operating in the y-z plane:

1. `forward_kinematics(q)` and `jacobian(q)` -- analytic FK and its Jacobian.
2. `ik_dls(fk, jac, q0, target, damping, gain, dt, max_iters)` -- damped
   least squares IK that drives the end effector to `target`.
3. `get_lemniscate_keypoint(t, a)` and `build_keypoints(count, width,
   x_offset, z_offset)` -- a figure-eight (lemniscate) trajectory used as a
   canonical "sweep the whole reachable workspace" test pattern.
4. `generate_quintic_spline_waypoints(start, end, n)` -- smooth,
   zero-velocity-and-acceleration-at-the-endpoints interpolation between two
   waypoints.
5. `pid_control(error_history, dt, Kp, Ki, Kd)` -- a textbook discrete PID
   control law.

A closed-loop simulation of a second-order joint (`simulate_second_order_pid`,
**provided**, not a TODO) then exercises your `pid_control` so you can see
`Kp` cause overshoot, `Kd` damp it, and `Ki` eliminate steady-state error
under a constant disturbance.

---

## Background (teaching section)

### Forward kinematics and the Jacobian

A 3-link planar arm is an **open kinematic chain**: joint angles are
absolute and *cumulative* -- link `i`'s orientation in the world frame is
`q[0] + q[1] + ... + q[i]`. With link lengths `(l1, l2, l3)`:

```
a1 = q1
a2 = q1 + q2
a3 = q1 + q2 + q3

y = l1*cos(a1) + l2*cos(a2) + l3*cos(a3)
z = l1*sin(a1) + l2*sin(a2) + l3*sin(a3)
```

The Jacobian `J = d(y,z)/d(q1,q2,q3)` maps a joint-velocity vector to an
end-effector velocity: `[ydot, zdot]^T = J @ qdot`. Because joint `i`
influences every link `j >= i` (rotating the shoulder moves the wrist along
with it, but rotating the wrist doesn't move the shoulder), each column `i`
sums contributions from links `i, i+1, ..., n`:

```
d(y)/dq_i = -sum_{j>=i} l_j * sin(a_j)
d(z)/dq_i = +sum_{j>=i} l_j * cos(a_j)
```

This is just term-by-term differentiation of the FK equations.

### Damped least squares IK

We want `qdot` such that `J @ qdot ~= gain * err` where `err = target - fk(q)`.
When `J` is square this is `qdot = J^-1 @ (gain * err)`. Two problems arise
in practice: (a) `J` may not be square (more/fewer joints than task-space
dimensions), and (b) near a **singularity** (e.g. the arm fully outstretched,
where one direction of end-effector motion requires infinite joint velocity)
`J` becomes ill-conditioned and a naive inverse explodes.

Damped least squares (DLS, also called the Levenberg-Marquardt
regularization) solves instead:

```
qdot = J^T (J J^T + lambda*I)^-1 (gain * err)
```

`lambda` (the `damping` argument) trades tracking accuracy for numerical
stability: as `lambda -> 0` this reduces to the (right) pseudo-inverse
solution; as `lambda` grows, `qdot` shrinks and stays bounded even when `J`
is singular. **Never form the inverse explicitly** -- solve the linear
system `(J J^T + lambda*I) x = gain*err` for `x` with `np.linalg.solve`,
then `qdot = J^T @ x`. This is both cheaper (no full inverse) and more
numerically stable (avoids amplifying conditioning errors).

The IK loop is a **discrete-time integrator**, not a one-shot solve: repeat
`q <- q + qdot * dt` until `||err|| < tol` or `max_iters` is hit. Clipping
`qdot` (e.g. to `[-2, 2]`) additionally bounds the per-step motion, which is
what keeps the loop from diverging for an unreachable target -- it simply
keeps taking small bounded steps toward (an unreachable) `target` forever
instead of blowing up.

```
        target
          x  <-- unreachable target: err never -> 0,
         /        but each step is bounded by clip(qdot) * dt
        /
   o---o---o   <-- 3-link arm reaching for it, converges to
   |     (base)   the boundary of its workspace disk
```

### Lemniscate keypoints

The lemniscate of Bernoulli (a figure eight) is a convenient parametric
curve for sweeping a robot arm's workspace during data collection or
evaluation -- it revisits the same region from multiple directions and
passes through (near) the origin, stressing the controller more than a
simple circle:

```
y(t) = a*cos(t) / (1 + sin(t)^2)
z(t) = a*cos(t)*sin(t) / (1 + sin(t)^2)
```

`t=0` gives `(a, 0)`; `t=pi/2` gives `(0, 0)` (the figure-eight's crossing
point). `build_keypoints` samples `count` points over `t in [0, 2*pi)` and
embeds them as `[x_offset, y, z + z_offset]` 3D points (a fixed x-plane the
arm's wrist sweeps within).

### Quintic time scaling

Linear interpolation between two waypoints has a velocity **discontinuity**
at both endpoints (it's moving, then instantly not). A cubic polynomial can
match zero velocity at the endpoints but leaves nonzero acceleration
(implying a torque/jerk discontinuity, i.e. mechanical stress and vibration
at the exact moment the arm starts/stops). The **quintic (5th-order)
time-scaling polynomial**

```
s(t) = 10*t^3 - 15*t^4 + 6*t^5,   t in [0, 1]
```

satisfies `s(0)=0`, `s(1)=1`, `s'(0)=s'(1)=0`, `s''(0)=s''(1)=0` -- it starts
and ends at rest with zero acceleration, i.e. maximally smooth ("minimum
jerk"-style) motion between two points. A waypoint trajectory is then
`waypoint(t) = start + (end - start) * s(t)`.

### PID control

Given a tracking-error history `e_0, e_1, ..., e_k` (oldest first) and
timestep `dt`:

```
P = e_k                                    (most recent error)
I = dt * sum(e_0 ... e_k)                  (accumulated error, area under curve)
D = (e_k - e_{k-1}) / dt   (or 0 if k=0)   (rate of change of error)

u = Kp*P + Ki*I + Kd*D
```

Intuition: `Kp` reacts to the current error (bigger error -> harder push, but
too high `Kp` overshoots because the controller keeps pushing even as the
system passes the target and its momentum carries it further). `Kd` opposes
the *rate* of change of error, damping oscillation/overshoot -- it's a
predictive brake. `Ki` accumulates error over time and is the only term that
can drive **steady-state error to zero under a constant disturbance or bias**
(e.g. gravity torque, static friction, a load) -- `Kp` alone always leaves
some residual error under constant load, because at the point where
`P`-driven torque exactly balances the disturbance, error stops shrinking.

---

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex07_ik_pid_trajectory
python test_exercise.py            # tests the reference solution.py
SIM_IMPL=exercise python test_exercise.py   # tests your attempt in exercise.py
```

Also runs under pytest: `pytest test_exercise.py -q`.

---

## Hints

<details>
<summary>Hint 1 (forward kinematics / Jacobian)</summary>

FK is three terms, one per link, each `l_i * [cos(cumulative_angle_i),
sin(cumulative_angle_i)]` summed together. The Jacobian is literally the
derivative of that sum with respect to each `q_i` -- for column `i`, only
links `j >= i` contribute (a joint moves everything distal to it, nothing
proximal). Write the cumulative angles `a1, a2, a3` once and reuse them in
both functions.
</details>

<details>
<summary>Hint 2 (damped least squares IK)</summary>

The whole update is two lines:
```python
x = np.linalg.solve(J @ J.T + damping * np.eye(m), gain * err)
qdot = J.T @ x
```
`m` is the task-space dimension (2 here: y, z). Don't use `np.linalg.inv`.
Clip `qdot` before integrating `q += qdot * dt`, and check `np.linalg.norm(err)
< 1e-3` *before* computing `J` each iteration so you exit early once
converged.
</details>

<details>
<summary>Hint 3 (PID and the D-term edge case)</summary>

`error_history` is an array where the *last* entry is the most recent error.
`P` is just `error_history[-1]`. `I` needs the `dt` multiplied in (it's
approximating an integral, i.e. an area, not a raw sum). `D` needs an
explicit `if len(error_history) > 1` guard -- with exactly one sample there
is no previous error to difference against, so `D` must be `0`, not `nan`
or a divide-by-zero.
</details>

---

## Model solution walkthrough

`forward_kinematics` / `jacobian`: compute the three cumulative angles once,
then FK is a two-line sum and the Jacobian falls straight out of
differentiating `cos`/`sin` term by term (`d/dq cos(a) = -sin(a) * da/dq`,
and `da_j/dq_i = 1` for `j >= i`, `0` otherwise).

`ik_dls`: a `for` loop over `max_iters`, computing `err = target - fk(q)`,
breaking early once `||err|| < 1e-3`, and otherwise stepping `q` by
`clip(J^T (J J^T + damping*I)^-1 (gain*err), -2, 2) * dt`. The function is
written against `fk`/`jac` **callables**, not hard-coded to this exercise's
arm, so it works unchanged with a MuJoCo model's `mj_jacSite`-based Jacobian
(as in hw2) or any other kinematic chain.

`get_lemniscate_keypoint` / `build_keypoints`: direct formula plug-in, plus
`np.linspace(0, 2*pi, count, endpoint=False)` (excluding the endpoint avoids
duplicating `t=0` at the end of the loop).

`quintic_time_scaling` / `generate_quintic_spline_waypoints`: the polynomial
is one line; the waypoint generator broadcasts `s(t)` against `(end - start)`
-- watch the shapes: `start`/`end` can be scalars or vectors, so
`np.atleast_1d` plus explicit broadcasting keeps both cases correct without
branching logic in the interpolation itself.

`pid_control`: three lines (P, I, D) plus the weighted sum. The D-term guard
(`if len(errors) > 1 else 0`) is the one line candidates most often get
wrong (either omitting it -- crash on the first control step -- or getting
the array indexing backwards).

**Common mistakes:**
- Forgetting the `dt` factor on the I-term (or applying it to D instead of
  I) -- changes the effective gain by orders of magnitude as `dt` varies.
- Using `np.linalg.inv` instead of `np.linalg.solve` -- works numerically in
  easy cases but is both slower and less stable near singularities, exactly
  where DLS is supposed to help.
- Off-by-one in the cumulative-angle Jacobian (forgetting that joint `i`
  affects links `i` *and later*, not just link `i`).
- Not damping at all (`damping=0`) -- reduces to the plain pseudo-inverse,
  which is fine far from singularities but diverges near one.

---

## Interview follow-up questions

**Q1: Damped least squares vs. the plain Moore-Penrose pseudo-inverse -- when
does the difference matter, and what do you lose by adding damping?**

The pseudo-inverse `J^+= J^T(JJ^T)^-1` is the minimum-norm exact solution
when `J` is full rank, and it's what DLS reduces to as `lambda -> 0`. It
matters near a **singular configuration** (e.g. this arm fully outstretched
along a joint-limit boundary): `JJ^T` becomes near-singular, its inverse
has huge entries, and `qdot` explodes -- a small position error near a
singularity produces a huge, physically unrealizable joint-velocity command.
Damping trades a small **steady-state tracking bias** (you converge to
slightly the wrong pose, or converge more slowly) for **bounded,
well-conditioned commands** everywhere, including at singularities. In
production you'd typically make `lambda` adaptive (small away from
singularities for accuracy, larger near them for safety) -- a
manipulability-index-scheduled damping is a common trick.

**Q2: Why analytic IK/Jacobians here instead of numerical (finite-difference)
Jacobians, and when would you reach for the numerical version anyway?**

Analytic Jacobians are exact, cheap (one evaluation, no extra FK calls), and
differentiable in closed form, which matters when you're computing this
inside a tight control loop at hundreds of Hz. Numerical (finite-difference)
Jacobians are the right choice when the forward kinematics is a black box
you can't or don't want to differentiate by hand -- a full MuJoCo/Isaac Sim
model with contacts, a neural dynamics model, or any FK pipeline where
deriving the analytic Jacobian by hand doesn't scale with the number of
joints. The trade-off is `O(n)` extra FK evaluations per Jacobian (one
perturbation per joint) and a step-size-dependent numerical error, which
matters more the closer you get to a singularity -- exactly where you need
the Jacobian to be *most* accurate.

**Q3: The lemniscate keypoint trajectory breaks IK convergence when you
increase `width`. Why, concretely?**

Two independent failure modes, and a strong answer separates them:
(a) **Reachability**: the lemniscate's max radius from origin is
`a` (at `t=0`), so once `width > sum(link_lengths)` (here `0.30 m`) points
on the curve are geometrically outside the arm's workspace -- no joint
configuration reaches them, full stop, regardless of the IK algorithm.
(b) **Conditioning near singularities**: even for `width` values that are
technically reachable, some configurations that satisfy the FK equation lie
near kinematic singularities (e.g. two links folded back on each other),
where the Jacobian becomes ill-conditioned, so DLS converges slowly or gets
damped into a locally-bounded but non-converging oscillation. (Note: this
exercise's `forward_kinematics` / `jacobian` / `ik_dls` never define or
enforce joint limits -- `q` is free to take any real value here, so
mechanical-range violations are out of scope for the code as written; on
real hardware you would add joint limits as an extra failure mode on top of
this.) In practice you'd check both: compute the workspace boundary
analytically (or via sampling) *before* committing to a trajectory, and log
IK-convergence failures per-keypoint during data collection rather than
silently keeping a bad demonstration.

**Q4: How would you choose `dt` for the IK integrator vs. the actual control
loop's `dt`?**

They can and often should differ. The IK integrator's `dt` is a **numerical
optimization step size** for an offline (or one-shot) solve -- you want it
large enough to converge in few iterations but small enough that `qdot`
clipping doesn't dominate the dynamics (i.e. `dt` shouldn't be the binding
constraint before the clip is). The control loop's `dt` is a **real-time
sampling period** dictated by your actuator/sensor bandwidth (e.g. 500 Hz
= 2 ms for a torque-controlled arm) -- too large and you get discretization
error and instability in the closed loop (a high-`Kp`/low-`damping` PID with
too coarse a `dt` will visibly oscillate more, as forward Euler integration
of a stiff system becomes marginally stable); too small wastes compute and
can amplify sensor noise in the D-term (`(e_k - e_{k-1})/dt` blows up as
`dt -> 0` if `e_k - e_{k-1}` is dominated by measurement noise rather than
true signal -- a classic reason production PID loops low-pass-filter the
derivative term).

---

## What a strong senior candidate says

This exercise is small, but every piece of it recurs at the systems level
in the Agile Robots pipeline described in the JD:

- **Data collection.** Scripted rollouts and teleop-assist trajectories
  (hw3-style zarr datasets) are generated by exactly this IK + trajectory +
  PID stack. If `ik_dls` silently returns a non-converged `q` for an
  aggressive keypoint (rather than the caller checking convergence and
  discarding/flagging the demo), you silently poison the dataset with
  physically-inconsistent state-action pairs -- a decision at the collection
  stage (accepting a bad IK solve) directly degrades imitation-learning
  policy quality downstream, the exact "systems-level thinking" the JD
  calls out explicitly.
- **Data valuation / curation.** The reachability and conditioning failure
  modes above (Q3) are a concrete, checkable data-quality signal:
  per-keypoint IK residual and manipulability index are cheap metrics you
  can log at collection time and use later to discard or down-weight
  low-quality trajectories, rather than discovering the problem only after
  a policy trained on them underperforms.
- **Simulation and sim-to-real.** The same DLS recipe (with `damping`
  scheduled by proximity to a singularity) is what drives scripted/procedural
  task generation in Isaac Sim / MuJoCo for synthetic data -- and a policy
  trained only on trajectories that stayed well clear of singularities in
  sim will have a coverage gap exactly where the real robot, with its own
  calibration error and backlash, is most likely to end up.
- **Evaluation and deployment.** A production evaluation harness should
  reject "success" that only happened because the PID gains happened to be
  loose enough to avoid actuator saturation, or accept large steady-state
  error as acceptable when a small `Ki` term would have removed it -- the
  overshoot-vs-damping and steady-state-error-vs-`Ki` trade-offs shown by
  `simulate_second_order_pid` are exactly the kind of thing a real
  deployment eval should be measuring (settling time, overshoot, steady-
  state error under load) rather than a binary pass/fail.

---

## Course files this mirrors

- `hw2_robot_control_mdps/exercises/ex1.py` -- `get_lemniscate_keypoint`,
  `build_keypoints`, `ik_track` (the MuJoCo-based version of `ik_dls`, same
  damped-least-squares recipe with `np.linalg.solve`).
- `hw2_robot_control_mdps/exercises/ex2.py` -- `generate_quintic_spline_waypoints`,
  `pid_control` (identical spec, reproduced here verbatim).
- `hw2_robot_control_mdps/scripts/inverse_kinematics.py`,
  `hw2_robot_control_mdps/scripts/pid_control.py`,
  `hw2_robot_control_mdps/scripts/quintic_splines.py` -- reference scripts
  in the same homework.
- `sim/materials` lecture `L13_Optimal_Control` (digested in
  `sim/research_notes/lecture_L13_optimal_control.md`) covers the classical-
  control counterpart (LQR, MPC, iLQR/DDP) to this exercise's reactive
  DLS-IK + PID approach -- useful context for the "when would you reach for
  MPC instead of IK+PID" follow-up if it comes up live.
