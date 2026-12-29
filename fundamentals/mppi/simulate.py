"""The closed loop for MPPI: measure, plan, apply the first input, repeat.

The loop, the car, the path and the obstacles are those of `fundamentals/iterative_mpc`.
`run_mppi` returns the same `Run` record as `run_kinematic` there. So one `summary()`
compares both controllers.
"""

import numpy as np

from ..iterative_mpc import scene
from ..iterative_mpc.model import step
from ..iterative_mpc.path import reference, tracking_errors
from ..iterative_mpc.simulate import Run, clearance_to
from .car import cost_terms, pack_obstacles


def plan_violation(car, plan, ref, u_last, obstacles):
    """How far the plan leaves the lane or enters a safety distance, in meters, for each step (T+1,)."""
    table, mask = pack_obstacles(obstacles, max(1, len(obstacles or ())))
    x, y = plan.states[:, 0], plan.states[:, 1]
    cross = -np.sin(ref[3]) * (x - ref[0]) + np.cos(ref[3]) * (y - ref[1])
    lane = np.maximum(np.abs(cross) - car.track_inner, 0.0)
    time = np.arange(len(x)) * car.dt
    inside = np.zeros_like(x)
    for row, on in zip(table, mask):
        distance = np.hypot(x - row[0] - row[3] * time, y - row[1] - row[4] * time)
        inside = np.maximum(inside, on * np.maximum(row[2] + car.clearance - distance, 0.0))
    out = np.maximum(lane, inside)
    out[0] = 0.0  # step 0 is the measured state: the plan cannot change it
    return out


def run_mppi(mppi, track, start=scene.START, target_speed=scene.TARGET_SPEED, obstacles=(), sensor="nearest",
             max_time=80.0, goal_threshold=scene.GOAL_THRESHOLD, keep_plans=False, keep_samples=False, seed=None):
    """Drives the bicycle model along the track until the goal or `max_time`.

    sensor        "nearest": the controller gets the one obstacle that `scene.detect` returns,
                  as the MPC does. "all": it gets each obstacle of the scene.
    keep_plans    True: the run keeps the plan of each cycle (`run.plans`).
    keep_samples  True: the run keeps rollouts with their weights (`run.extra["fans"]`).
    """
    mppi.reset(seed)
    car, dt = mppi.car, mppi.dt
    state = np.array(start, dtype=float)
    log = {k: [] for k in ("t", "inputs", "cte", "heading", "solve", "ok", "slack", "clear", "cost", "ess")}
    states, plans, seen, fans = [state.copy()], [], [], []
    s_hint, reached, t = None, False, 0.0
    while t < max_time - 1e-9:
        if np.hypot(*(state[:2] - track.end)) < goal_threshold:
            reached = True
            break
        world = scene.obstacle_states(obstacles, track, t)
        if sensor == "nearest":
            nearest = scene.detect(world, state)
            visible = [nearest] if nearest is not None else []
        elif sensor == "all":
            visible = list(world)
        else:
            raise ValueError(f"unknown sensor: {sensor}")
        ref, s_hint = reference(track, state, target_speed, mppi.horizon, dt, s_hint)
        u_last = mppi.last_input.copy()
        plan = mppi.plan(state, ref, visible, keep_samples=keep_samples)
        if keep_plans:
            plans.append(plan.states[:, :2].T.copy())
            seen.append(visible)
        if keep_samples:
            fans.append({"xy": plan.sample_states[:, :, :2].astype(np.float32),
                         "weights": np.asarray(plan.sample_weights), "costs": np.asarray(plan.sample_costs)})
        u = plan.inputs[0]
        state = step(state, u, dt, car.wheelbase)
        cte, heading_error = tracking_errors(track, state, s_hint)
        weights = np.asarray(plan.weights)
        for key, value in zip(log, (t, u.copy(), cte, heading_error, plan.solve_time, True,
                                    float(np.max(plan_violation(car, plan, ref, u_last, visible))),
                                    clearance_to(scene.obstacle_states(obstacles, track, t + dt), state,
                                                 car.width / 2.0),
                                    plan.cost, float(1.0 / np.sum(weights**2)))):
            log[key].append(value)
        states.append(state.copy())
        t += dt
    count = len(log["t"])
    run = Run(
        dt=dt, t=np.array(log["t"]), states=np.array(states).T, inputs=np.array(log["inputs"]).T.reshape(2, count),
        cte=np.array(log["cte"]), heading_error=np.array(log["heading"]), solve_time=np.array(log["solve"]),
        iterations=np.ones(count), ok=np.array(log["ok"], dtype=bool), slack=np.array(log["slack"]),
        clearance=np.array(log["clear"]), gap=np.zeros(count), reached=reached, plans=plans, seen=seen,
    )
    run.extra = {"plan_cost": np.array(log["cost"]), "effective_samples": np.array(log["ess"]), "fans": fans}
    return run


def input_change_rms(run):
    """How rough the driven inputs are: the RMS of the change between two cycles, for each input."""
    change = np.diff(np.hstack((np.zeros((2, 1)), run.inputs)), axis=1)
    return np.sqrt(np.mean(change**2, axis=1))
