"""The closed loop: measure, plan, apply the first input, repeat.

`run_kinematic` drives the bicycle model itself. The plant and the model of the
controller are the same equations, so each difference comes from the controller.
`mujoco_car.run_mujoco` uses the same cycle with a simulated car in place of the model.
Source of the loop: upstream mpc_demo_nosim.py, `MPCSim.run` (line 210).
"""

from dataclasses import dataclass, field

import numpy as np

from . import scene
from .model import rollout, step
from .path import ego_to_world, obstacle_to_ego, reference, to_ego, tracking_errors, wrap_angle


@dataclass
class Run:
    """What one closed-loop run did. One entry for each control cycle."""

    dt: float  # s, the length of one control cycle
    t: np.ndarray  # (K,) start time of each cycle, s
    states: np.ndarray  # (4, K+1) the state before each cycle, and the last state
    inputs: np.ndarray  # (2, K) the input that each cycle gave to the car
    cte: np.ndarray  # (K,) cross-track error after each cycle, m
    heading_error: np.ndarray  # (K,) heading error after each cycle, rad
    solve_time: np.ndarray  # (K,) wall time of each cycle, s
    iterations: np.ndarray  # (K,) QPs of each cycle
    ok: np.ndarray  # (K,) False where the solver found no solution
    slack: np.ndarray  # (K,) largest corridor violation of each plan, m
    clearance: np.ndarray  # (K,) free distance between the car and the nearest obstacle, m
    gap: np.ndarray  # (K,) plan gap of each cycle: the plan against the true model, m
    reached: bool  # the car came within the goal distance
    plans: list = field(default_factory=list)  # optional: world-frame plan of each cycle
    corridors: list = field(default_factory=list)  # optional: world-frame corridor edges
    seen: list = field(default_factory=list)  # optional: the obstacle that the sensor saw
    extra: dict = field(default_factory=dict)  # more signals of the MuJoCo run

    def summary(self):
        """The numbers that the lesson tables use."""
        warm = self.solve_time[1:] if len(self.solve_time) > 1 else self.solve_time
        return {
            "reached": bool(self.reached),
            "time_s": float(len(self.t) * self.dt),
            "cycles": int(len(self.t)),
            "cte_rmse_m": float(np.sqrt(np.mean(self.cte**2))),
            "cte_max_m": float(np.max(np.abs(self.cte))),
            "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(self.heading_error**2)))),
            "solver_failures": int(np.sum(~self.ok)),
            "qp_per_cycle": float(np.mean(self.iterations)),
            "solve_ms_first": float(self.solve_time[0] * 1e3),
            "solve_ms_median": float(np.median(warm) * 1e3),
            "solve_ms_max": float(np.max(warm) * 1e3),
            "slack_max_m": float(np.max(self.slack)),
            "plan_gap_median_m": float(np.median(self.gap)),
            "plan_gap_max_m": float(np.max(self.gap)),
            "plan_gap_over_1cm_share": float(np.mean(self.gap > 0.01)),
            "min_clearance_m": float(np.min(self.clearance)) if np.isfinite(self.clearance).any() else None,
        }


def plan_inputs(mpc, track, state, target_speed, obstacle, frame, s_hint, **solve_options):
    """Builds the reference for one cycle and solves it. Returns (plan, reference, s0, x0).

    frame "ego":   the car is the origin, so the measured state is [0, 0, v, 0].
    frame "world": the state and the reference keep their world coordinates.
    """
    ref_world, s0 = reference(track, state, target_speed, mpc.horizon, mpc.dt, s_hint)
    if frame == "ego":
        x0 = np.array([0.0, 0.0, state[2], 0.0])
        ref = to_ego(state, ref_world)
        obs = obstacle_to_ego(state, obstacle) if obstacle is not None else None
    elif frame == "world":
        x0, ref, obs = np.asarray(state, dtype=float), ref_world, obstacle
    else:
        raise ValueError(f"unknown frame: {frame}")
    return mpc.solve(x0, ref, obstacle=obs, **solve_options), ref, s0, x0


def plan_gap(mpc, x0, plan):
    """How far the plan is from the truth of the model, in meters.

    The QP predicts the states with linear models. This function applies the planned
    inputs to the nonlinear model. It returns the largest distance between the two
    position sequences. A gap of 0 means that the linear models told the truth.
    """
    if plan.x is None:
        return np.nan
    true_states = rollout(x0, plan.u, mpc.dt, mpc.vehicle.wheelbase)
    return float(np.max(np.hypot(*(plan.x[:2] - true_states[:2]))))


def plan_in_world(state, plan, ref, frame):
    """The planned positions and the corridor edges in world coordinates, for drawing."""
    normal = np.vstack((-np.sin(ref[3]), np.cos(ref[3])))
    edges = [ref[:2] + bound * normal for bound in plan.bounds]
    xy = None if plan.x is None else plan.x[:2]
    if frame == "ego":
        edges = [ego_to_world(state, e) for e in edges]
        xy = None if xy is None else ego_to_world(state, xy)
    return xy, edges


def clearance_to(obstacles, state, half_width):
    """Free distance from the side of the car to the nearest obstacle edge. inf without obstacles."""
    gaps = [np.hypot(o[0] - state[0], o[1] - state[1]) - o[2] - half_width for o in obstacles]
    return min(gaps) if gaps else np.inf


def run_kinematic(mpc, track, start=scene.START, target_speed=scene.TARGET_SPEED, obstacles=(),
                  frame="ego", max_time=80.0, goal_threshold=scene.GOAL_THRESHOLD,
                  wrap_heading=False, keep_plans=False, **solve_options):
    """Drives the bicycle model along the track until the goal or `max_time`.

    wrap_heading  True: the controller gets the heading in -pi to pi, as a compass gives it.
    solve_options go to `IterativeMpc.solve` (max_iter, mode, warm_start, ...).
    """
    mpc.reset()
    L, dt = mpc.vehicle.wheelbase, mpc.dt
    state = np.array(start, dtype=float)
    log = {k: [] for k in ("t", "inputs", "cte", "heading", "solve", "iters", "ok", "slack", "clear", "gap")}
    states, plans, corridors, seen = [state.copy()], [], [], []
    s_hint, reached, t = None, False, 0.0
    while t < max_time - 1e-9:
        if np.hypot(*(state[:2] - track.end)) < goal_threshold:
            reached = True
            break
        obstacle = scene.detect(scene.obstacle_states(obstacles, track, t), state)
        measured = state.copy()
        if wrap_heading:
            measured[3] = wrap_angle(measured[3])
        plan, ref, s_hint, x0 = plan_inputs(mpc, track, measured, target_speed, obstacle, frame, s_hint,
                                            **solve_options)
        if keep_plans:
            xy, edges = plan_in_world(measured, plan, ref, frame)
            plans.append(xy)
            corridors.append(edges)
            seen.append(obstacle)
        u = plan.u[:, 0]
        state = step(state, u, dt, L)
        world_obstacles = scene.obstacle_states(obstacles, track, t + dt)
        cte, heading_error = tracking_errors(track, state, s_hint)
        for key, value in zip(log, (t, u.copy(), cte, heading_error, plan.solve_time, plan.iterations,
                                    plan.ok, float(np.max(plan.slack)),
                                    clearance_to(world_obstacles, state, mpc.vehicle.width / 2.0),
                                    plan_gap(mpc, x0, plan))):
            log[key].append(value)
        states.append(state.copy())
        t += dt
    return Run(
        dt=dt, t=np.array(log["t"]), states=np.array(states).T, inputs=np.array(log["inputs"]).T,
        cte=np.array(log["cte"]), heading_error=np.array(log["heading"]),
        solve_time=np.array(log["solve"]), iterations=np.array(log["iters"]),
        ok=np.array(log["ok"], dtype=bool), slack=np.array(log["slack"]),
        clearance=np.array(log["clear"]), gap=np.array(log["gap"]), reached=reached, plans=plans,
        corridors=corridors, seen=seen,
    )
