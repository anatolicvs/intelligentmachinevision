"""Tests of the iterative MPC lesson.

Run from the repository root:
    pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc

Many tests compare our code with an independent computation: central differences,
SciPy, a second solver, plain NumPy, or the upstream controller in the submodule
third_party/mpc_python. The others check limits, frames and hand-made cases.
The upstream tests skip when the submodule is not present.
"""

import importlib.util
import json
import sys
from pathlib import Path as FilePath

import numpy as np
import pytest

pytest.importorskip("cvxpy")

from fundamentals.iterative_mpc import model, mujoco_car, scene, simulate  # noqa: E402
from fundamentals.iterative_mpc import path as P  # noqa: E402
from fundamentals.iterative_mpc.controller import IterativeMpc, MpcConfig, objective  # noqa: E402

REPO = FilePath(__file__).resolve().parents[3]
UPSTREAM = REPO / "third_party" / "mpc_python" / "mpc_python"
RESULTS = FilePath(__file__).resolve().parents[1] / "figures" / "iterative_mpc_results.json"
L = model.Vehicle().wheelbase
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None and mujoco_car.available()
needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs MuJoCo and the submodule third_party/mpc_python")


@pytest.fixture(scope="module")
def track():
    return P.spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)


@pytest.fixture(scope="module")
def slalom():
    return P.spline_path(*scene.slalom_waypoints(), scene.PATH_STEP)


@pytest.fixture(scope="module")
def shared_mpc():
    return IterativeMpc()


@pytest.fixture
def mpc(shared_mpc):
    """One controller for the module (the build takes time), reset before each test."""
    shared_mpc.reset()
    return shared_mpc


@pytest.fixture(scope="module")
def upstream():
    """The upstream package (cvxpy_mpc) and its utils module, used as an oracle."""
    if not (UPSTREAM / "cvxpy_mpc" / "cvxpy_mpc.py").exists():
        pytest.skip("the submodule third_party/mpc_python is not checked out")
    pytest.importorskip("yaml")
    sys.path.insert(0, str(UPSTREAM))
    try:
        import cvxpy_mpc
        from cvxpy_mpc import utils
    finally:
        sys.path.remove(str(UPSTREAM))
    return cvxpy_mpc, utils


def curve_case(track, mpc, state=(4.2, 2.1, 0.8, 1.0)):
    """A car beside a curve of the track: the measured state and the reference, in the ego frame."""
    state = np.array(state)
    ref_world, _ = P.reference(track, state, 1.0, mpc.horizon, mpc.dt)
    return np.array([0.0, 0.0, state[2], 0.0]), P.to_ego(state, ref_world)


def straight_case(mpc, speed=1.0):
    """A car on a straight path along the x axis."""
    n = mpc.horizon + 1
    ref = np.vstack((np.arange(n) * mpc.dt * 1.0, np.zeros(n), np.ones(n), np.zeros(n)))
    return np.array([0.0, 0.0, speed, 0.0]), ref


# ------------------------------------------------------------------------ the model


def test_jacobians_match_central_differences():
    rng = np.random.default_rng(0)
    for _ in range(100):
        x = rng.uniform([-5, -5, -1.5, -np.pi], [5, 5, 1.5, np.pi])
        u = rng.uniform([-1.0, -0.38], [1.0, 0.38])
        A, B = model.jacobians(x, u, L)
        A_num, B_num = model.jacobians_numeric(x, u, L)
        assert np.allclose(A, A_num, atol=1e-7)
        assert np.allclose(B, B_num, atol=1e-7)


def test_jacobians_do_not_depend_on_the_position():
    u = np.array([0.3, 0.2])
    A1, B1 = model.jacobians(np.array([0.0, 0.0, 1.0, 0.4]), u, L)
    A2, B2 = model.jacobians(np.array([7.0, -3.0, 1.0, 0.4]), u, L)
    assert np.array_equal(A1, A2) and np.array_equal(B1, B2)


def test_linear_model_is_exact_at_its_point_and_second_order_away():
    x, u, dt = np.array([1.0, 2.0, 1.0, 0.4]), np.array([0.3, 0.2]), 0.2
    Ad, Bd, cd = model.linearize(x, u, dt, L)
    assert np.allclose(Ad @ x + Bd @ u + cd, model.step(x, u, dt, L), atol=1e-12)
    errors = []
    for offset in (0.4, 0.2, 0.1):
        away = x + np.array([0.0, 0.0, 0.0, offset])
        errors.append(np.linalg.norm(Ad @ away + Bd @ u + cd - model.step(away, u, dt, L)))
    # Half the distance gives a quarter of the error.
    assert 3.5 < errors[0] / errors[1] < 4.5
    assert 3.5 < errors[1] / errors[2] < 4.5


def test_euler_error_falls_with_the_step_size():
    from scipy.integrate import solve_ivp

    x0, u, total = np.array([0.0, 0.0, 0.5, 0.0]), np.array([0.2, 0.25]), 2.0
    exact = solve_ivp(lambda t, x: model.f(x, u, L), (0.0, total), x0, rtol=1e-10, atol=1e-12).y[:, -1]
    errors = []
    for dt in (0.2, 0.1, 0.05):
        count = int(round(total / dt))
        end = model.rollout(x0, np.tile(u[:, None], (1, count)), dt, L)[:, -1]
        errors.append(np.linalg.norm(end[:2] - exact[:2]))
    # Forward Euler is a first-order method: half the step gives half the error.
    assert 1.7 < errors[0] / errors[1] < 2.3
    assert 1.7 < errors[1] / errors[2] < 2.3


def test_models_around_the_true_motion_reproduce_it():
    rng = np.random.default_rng(3)
    x0, dt, count = np.array([0.0, 0.0, 0.8, 0.1]), 0.2, 25
    inputs = np.vstack((rng.uniform(-1, 1, count), rng.uniform(-0.38, 0.38, count)))
    truth = model.rollout(x0, inputs, dt, L)
    exact_models = [model.linearize(truth[:, k], inputs[:, k], dt, L) for k in range(count)]
    assert np.allclose(model.predict_linear(x0, inputs, exact_models), truth, atol=1e-10)
    one_model = [model.linearize(x0, inputs[:, 0], dt, L)] * count
    assert np.abs(model.predict_linear(x0, inputs, one_model) - truth).max() > 0.1


# ------------------------------------------------------------------------- the path


def test_path_goes_through_the_waypoints_with_even_spacing(track):
    for wx, wy in zip(scene.WAYPOINTS_X, scene.WAYPOINTS_Y):
        assert np.min(np.hypot(track.xy[0] - wx, track.xy[1] - wy)) < 0.03
    spacing = np.diff(track.s)
    assert np.allclose(spacing, spacing.mean(), rtol=2e-2)
    assert abs(spacing.mean() - scene.PATH_STEP) < 1e-3


def test_path_heading_and_curvature_agree_with_finite_differences(track):
    chord = np.unwrap(np.arctan2(np.diff(track.xy[1]), np.diff(track.xy[0])))
    middle = 0.5 * (track.heading[:-1] + track.heading[1:])
    assert np.max(np.abs(chord - middle)) < 2e-3
    assert np.max(np.abs(np.gradient(track.heading, track.s) - track.curvature)[2:-2]) < 0.02


def test_path_matches_upstream(track, upstream):
    _, utils = upstream
    theirs = utils.compute_path_from_wp(list(scene.WAYPOINTS_X), list(scene.WAYPOINTS_Y), scene.PATH_STEP)
    assert theirs.shape[1] == track.xy.shape[1]
    assert np.max(np.abs(theirs[:2] - track.xy)) < 2e-3
    # Upstream takes the heading from differences of neighbors, we take it from the spline.
    assert np.max(np.abs(theirs[2] - track.heading)) < 0.02


def test_project_returns_the_distance_and_the_side(track):
    for s in (2.0, 11.3, 20.0, 30.0):
        x, y, heading = P.sample(track, s)
        for offset in (-0.3, 0.25):
            position = (x - np.sin(heading) * offset, y + np.cos(heading) * offset)
            s_found, offset_found = P.project(track, position)
            assert abs(s_found - s) < 0.03
            assert abs(offset_found - offset) < 5e-3
            s_hint, _ = P.project(track, position, s_hint=s - 0.5)
            assert abs(s_hint - s_found) < 1e-9


def test_frames_round_trip(track):
    state = np.array([4.2, 2.1, 0.8, 1.0])
    ref, _ = P.reference(track, state, 1.0, 25, 0.2)
    ego = P.to_ego(state, ref)
    assert np.allclose(P.ego_to_world(state, ego[:2]), ref[:2], atol=1e-12)
    assert np.allclose(np.hypot(*np.diff(ego[:2], axis=1)), np.hypot(*np.diff(ref[:2], axis=1)))
    assert np.allclose(np.diff(ego[3]), np.diff(ref[3]))
    assert abs(ego[3, 0]) <= np.pi
    # Two more full turns of the car change nothing in the ego frame.
    assert np.allclose(P.to_ego(state + np.array([0.0, 0.0, 0.0, 4.0 * np.pi]), ref), ego, atol=1e-9)
    obstacle = (5.0, 3.0, 0.3, 0.1, -0.2)
    seen = P.obstacle_to_ego(state, obstacle)
    assert np.allclose(P.ego_to_world(state, np.array([[seen[0]], [seen[1]]]))[:, 0], obstacle[:2])
    assert np.isclose(np.hypot(seen[3], seen[4]), np.hypot(0.1, 0.2))


def test_reference_matches_upstream(track, upstream):
    _, utils = upstream
    theirs_path = utils.compute_path_from_wp(list(scene.WAYPOINTS_X), list(scene.WAYPOINTS_Y), scene.PATH_STEP)
    state = np.array([4.2, 2.1, 0.8, 1.0])
    ours = P.to_ego(state, P.reference(track, state, 1.0, 25, 0.2)[0])
    theirs = utils.get_ref_trajectory(state, theirs_path, 1.0, 5.0, 0.2)
    difference = np.abs(ours - theirs).max(axis=1)
    # Upstream starts at the nearest path point (grid of 0.05 m) that is not behind the car.
    # We start at the nearest point of a segment.
    assert difference[:2].max() < 0.06
    assert difference[2] == 0.0
    assert difference[3] < 0.06


# ------------------------------------------------------------------------ the scene


def test_corridor_matches_upstream(track, mpc, upstream):
    package, _ = upstream
    theirs = package.MPC("config/mpc.yaml")
    _, ref = curve_case(track, mpc)
    rng = np.random.default_rng(1)
    active = 0
    for _ in range(60):
        obstacle = (rng.uniform(0.0, 5.0), rng.uniform(-1.0, 1.0), rng.uniform(0.2, 0.6),
                    rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3))
        lower, upper = scene.corridor_bounds(ref, obstacle, mpc.dt, mpc.clearance, mpc.track_inner)
        theirs._set_corridor(ref, obstacle)
        assert np.allclose(np.vstack((lower, upper)), theirs.lateral_bounds)
        active += int((lower > -mpc.track_inner).any() or (upper < mpc.track_inner).any())
    assert active > 20  # most of the random obstacles do change the corridor
    lower, upper = scene.corridor_bounds(ref, None, mpc.dt, mpc.clearance, mpc.track_inner)
    assert np.all(lower == -mpc.track_inner) and np.all(upper == mpc.track_inner)


def test_corridor_side_rule(mpc):
    _, ref = straight_case(mpc)
    gap = 0.3 + mpc.clearance
    lower, upper = scene.corridor_bounds(ref, (2.0, -0.2, 0.3, 0.0, 0.0), mpc.dt, mpc.clearance, mpc.track_inner)
    beside = np.abs(ref[0] - 2.0) < gap
    assert np.allclose(lower[beside], -0.2 + gap) and np.all(upper == mpc.track_inner)  # pass on the left
    lower, upper = scene.corridor_bounds(ref, (2.0, 0.2, 0.3, 0.0, 0.0), mpc.dt, mpc.clearance, mpc.track_inner)
    assert np.allclose(upper[beside], 0.2 - gap) and np.all(lower == -mpc.track_inner)  # pass on the right


def test_sensor_sees_only_the_wedge_in_front():
    state = np.array([0.0, 0.0, 1.0, 0.0])
    ahead, near = (3.0, 0.0, 0.3, 0.0, 0.0), (1.5, 0.3, 0.3, 0.0, 0.0)
    assert scene.detect([ahead], state) == ahead
    assert scene.detect([ahead, near], state) == near
    assert scene.detect([(-2.0, 0.0, 0.3, 0.0, 0.0)], state) is None  # behind the car
    assert scene.detect([(0.0, 2.0, 0.3, 0.0, 0.0)], state) is None  # beside the car
    assert scene.detect([(6.0, 0.0, 0.3, 0.0, 0.0)], state) is None  # too far
    assert scene.detect([], state) is None


def test_obstacles_move_along_the_path(track):
    before = scene.obstacle_states(scene.OBSTACLES, track, 0.0)
    after = scene.obstacle_states(scene.OBSTACLES, track, 2.0)
    for config, a, b in zip(scene.OBSTACLES, before, after):
        s_a, offset_a = P.project(track, a[:2])
        s_b, _ = P.project(track, b[:2])
        assert abs(offset_a - config["lateral_offset"]) < 0.02
        assert abs((s_b - s_a) - 2.0 * config["speed"]) < 0.05
        assert np.isclose(np.hypot(a[3], a[4]), config["speed"])


# ------------------------------------------------------------------- the controller


def test_problem_follows_the_dpp_rules(mpc):
    assert mpc.problem.is_dcp(dpp=True)
    assert mpc.horizon == 25
    assert sum(v.size for v in mpc.problem.variables()) == 4 * 26 + 2 * 25 + 25


def test_plan_keeps_the_limits_and_the_linear_models(track, mpc):
    x0, ref = curve_case(track, mpc)
    plan = mpc.solve(x0, ref, eps=1e-7)
    car, tol = mpc.vehicle, 1e-4
    assert plan.ok and plan.iterations == 1
    assert np.allclose(plan.x[:, 0], x0, atol=tol)
    assert np.abs(plan.u[0]).max() <= car.max_acc + tol
    assert np.abs(plan.u[1]).max() <= car.max_steer + tol
    assert np.abs(plan.x[2, 1:]).max() <= car.max_speed + tol
    change = np.diff(np.hstack((np.zeros((2, 1)), plan.u)), axis=1)
    assert np.abs(change[0]).max() <= car.max_d_acc * mpc.dt + tol
    assert np.abs(change[1]).max() <= car.max_d_steer * mpc.dt + tol
    # The first cycle makes its models around the reference with zero inputs.
    models = mpc.linear_models(ref, np.zeros((2, mpc.horizon)))
    assert np.allclose(model.predict_linear(x0, plan.u, models), plan.x, atol=1e-4)


def test_objective_equals_the_value_of_cvxpy(track, mpc):
    x0, ref = curve_case(track, mpc)
    plan = mpc.solve(x0, ref, solver="CLARABEL")
    assert plan.slack.max() < 1e-6
    assert np.isclose(objective(mpc.config, plan.x, plan.u, ref, np.zeros(2)), plan.cost, rtol=1e-6)


def test_two_solvers_agree(track, mpc):
    x0, ref = curve_case(track, mpc)
    first = mpc.solve(x0, ref, solver="OSQP", eps=1e-8, commit=False)
    second = mpc.solve(x0, ref, solver="CLARABEL", commit=False)
    assert np.allclose(first.x, second.x, atol=1e-4)
    assert np.allclose(first.u, second.u, atol=1e-4)


def test_matches_the_upstream_controller(track, mpc, upstream):
    package, _ = upstream
    x0, ref = curve_case(track, mpc)
    theirs = package.MPC("config/mpc.yaml")
    for _ in range(3):  # the first cycle and two cycles with a warm start
        x_theirs, u_theirs = theirs.solve(x0, ref)
        plan = mpc.solve(x0, ref)
        assert np.abs(plan.x - x_theirs).max() < 1e-4
        assert np.abs(plan.u - u_theirs).max() < 1e-4
    theirs = package.MPC("config/mpc.yaml")
    mpc.reset()
    obstacle = (1.5, -0.1, 0.3, 0.0, 0.0)
    x_theirs, u_theirs = theirs.solve(x0, ref, obstacle=obstacle)
    plan = mpc.solve(x0, ref, obstacle=obstacle)
    assert np.abs(plan.x - x_theirs).max() < 1e-4
    assert np.abs(plan.u - u_theirs).max() < 1e-4


def test_each_qp_shrinks_the_plan_gap(track, mpc):
    i = int(np.argmax(np.abs(track.curvature)))
    x, y, heading = P.sample(track, track.s[i] - 1.0)
    state = np.array([x - 0.3 * np.sin(heading), y + 0.3 * np.cos(heading), 1.0, heading + np.radians(25.0)])
    x0, ref = curve_case(track, mpc, state)
    gaps, costs, guess = [], [], None
    for _ in range(4):
        plan = mpc.solve(x0, ref, guess=guess, commit=False, eps=1e-6)
        truth = model.rollout(x0, plan.u, mpc.dt, L)
        gaps.append(simulate.plan_gap(mpc, x0, plan))
        costs.append((plan.cost, objective(mpc.config, truth, plan.u, ref, np.zeros(2))))
        guess = (plan.x, plan.u)
    assert gaps[0] > 0.1  # the first QP expects a motion that the car does not make
    assert gaps[1] < gaps[0] / 10 and gaps[2] < gaps[1] / 10 and gaps[3] < gaps[2] / 10
    assert abs(costs[0][0] - costs[0][1]) > 10.0  # the first QP is too hopeful about its cost
    assert abs(costs[3][0] - costs[3][1]) < 1e-2


def test_warm_start_guess_starts_at_the_measured_state(track, mpc):
    x0, ref = curve_case(track, mpc)
    plan = mpc.solve(x0, ref)
    measured = np.array([0.05, -0.02, 0.9, 0.1])
    x_guess, u_guess = mpc.initial_guess(measured, ref)
    assert np.allclose(x_guess[:, 0], measured)
    assert np.array_equal(u_guess[:, :-1], plan.u[:, 1:]) and np.array_equal(u_guess[:, -1], plan.u[:, -1])
    # The guess is the old plan, moved as one stiff piece: its shape does not change.
    assert np.allclose(np.hypot(*np.diff(x_guess[:2, :-1], axis=1)), np.hypot(*np.diff(plan.x[:2, 1:], axis=1)))
    assert np.allclose(np.diff(x_guess[3, :-1]), np.diff(plan.x[3, 1:]))


def test_rate_limit_counts_from_the_last_applied_input(track, mpc):
    x0, ref = curve_case(track, mpc)
    first = mpc.solve(x0, ref)
    assert np.array_equal(mpc.last_input(), first.u[:, 0])
    second = mpc.solve(x0, ref, warm_start=False)  # drops the guess, keeps the last input
    assert abs(second.u[0, 0] - first.u[0, 0]) <= mpc.vehicle.max_d_acc * mpc.dt + 1e-3
    assert abs(second.u[1, 0] - first.u[1, 0]) <= mpc.vehicle.max_d_steer * mpc.dt + 1e-3
    probe = mpc.solve(x0, ref, commit=False)
    assert np.array_equal(mpc.last_input(), second.u[:, 0]) and probe.ok


def test_blocked_lane_hard_fails_and_soft_gives_way():
    hard, soft = IterativeMpc(config=MpcConfig(slack="hard")), IterativeMpc()
    x0, ref = straight_case(soft)
    blocker = (2.5, 0.0, 0.5, 0.0, 0.0)  # 0.30 m beside it; the car with its margins needs 0.46 m
    plan_hard = hard.solve(x0, ref, obstacle=blocker)
    assert not plan_hard.ok and plan_hard.x is None
    assert plan_hard.u[0, 0] == -hard.vehicle.max_acc and plan_hard.u[1, 0] == 0.0  # the brake plan
    plan_soft = soft.solve(x0, ref, obstacle=blocker)
    assert plan_soft.ok
    assert plan_soft.bounds[0].max() > plan_soft.bounds[1].min()  # the corridor is empty
    assert 0.05 < plan_soft.slack.max() < 0.2


def test_linear_price_is_exact_above_the_multiplier():
    hard = IterativeMpc(config=MpcConfig(slack="hard"))
    x0, ref = straight_case(hard)
    obstacle = (2.5, -0.25, 0.3, 0.0, 0.0)
    plan = hard.solve(x0, ref, obstacle=obstacle, solver="CLARABEL", max_iter=10, tolerance=1e-6)
    guess = (plan.x, plan.u)
    hard.solve(x0, ref, obstacle=obstacle, solver="CLARABEL", guess=guess, commit=False)
    multiplier = max(float(np.max(np.abs(c.dual_value))) for c in hard.corridor_constraints)
    assert multiplier > 1.0

    def violation(kind, factor):
        soft = IterativeMpc(config=MpcConfig(slack=kind, slack_penalty=factor * multiplier))
        return soft.solve(x0, ref, obstacle=obstacle, solver="CLARABEL", guess=guess, commit=False).slack.max()

    assert violation("linear", 2.0) < 1e-6  # above the multiplier: no violation at all
    assert violation("linear", 0.5) > 1e-3  # below it: the plan pays and cuts the corner
    assert violation("quadratic", 2.0) > 1e-3  # a quadratic price always leaves a violation


def test_speed_above_the_limit(mpc, upstream):
    package, _ = upstream
    x0, ref = straight_case(mpc, speed=1.51)  # the limit is 1.5 m/s
    plan = mpc.solve(x0, ref)
    assert plan.ok and plan.u[0, 0] < 0.0  # our QP bounds the speed from step 1 on, so it slows down
    theirs = package.MPC("config/mpc.yaml")
    x_theirs, u_theirs = theirs.solve(x0, ref)
    # Upstream bounds the measured speed too (cvxpy_mpc.py line 332). No plan can change it.
    assert x_theirs is None and u_theirs[0, 0] == -theirs.max_acc


# ------------------------------------------------------------------ the closed loop


def test_slalom_run_reaches_the_goal_and_repeats_exactly(mpc, slalom):
    options = dict(start=(0.0, 0.0, 0.0, 0.0), target_speed=1.4)
    first = simulate.run_kinematic(mpc, slalom, **options)
    summary = first.summary()
    assert summary["reached"] and summary["solver_failures"] == 0
    assert summary["cte_rmse_m"] < 0.04 and summary["cte_max_m"] < 0.08
    car = mpc.vehicle
    assert np.abs(first.inputs[0]).max() <= car.max_acc + 1e-3
    assert np.abs(first.inputs[1]).max() <= car.max_steer + 1e-3
    assert np.abs(first.states[2]).max() <= car.max_speed + 1e-3
    assert np.abs(np.diff(first.inputs[1])).max() <= car.max_d_steer * mpc.dt + 2e-3
    second = simulate.run_kinematic(mpc, slalom, **options)
    assert np.array_equal(first.states, second.states)


def test_feedback_hides_a_bad_model_but_the_plan_gap_shows_it(mpc, slalom):
    options = dict(start=(0.0, 0.0, 0.0, 0.0), target_speed=1.4)
    good = simulate.run_kinematic(mpc, slalom, **options).summary()
    crude = simulate.run_kinematic(mpc, slalom, mode="current", **options).summary()
    assert crude["reached"] and crude["cte_rmse_m"] < 2.0 * good["cte_rmse_m"]
    assert crude["plan_gap_median_m"] > 100.0 * good["plan_gap_median_m"]
    assert good["plan_gap_median_m"] < 1e-3


def test_car_keeps_the_margin_to_moving_obstacles(mpc, track):
    run = simulate.run_kinematic(mpc, track, obstacles=scene.OBSTACLES, max_time=16.0, keep_plans=True)
    assert any(obstacle is not None for obstacle in run.seen)
    assert np.min(run.clearance) > 0.12  # the margin of the plan is 0.15 m
    blind = simulate.run_kinematic(mpc, track, max_time=16.0)
    hits = [min(np.hypot(o[0] - blind.states[0, k + 1], o[1] - blind.states[1, k + 1]) - o[2] - mpc.vehicle.width / 2
                for o in scene.obstacle_states(scene.OBSTACLES, track, (k + 1) * mpc.dt))
            for k in range(len(blind.t))]
    assert min(hits) < 0.0  # without the corridor the same run drives through an obstacle


# ------------------------------------------------------------------- the MuJoCo car


@needs_mujoco
def test_mujoco_body_origin_lies_ahead_of_the_rear_axle():
    response = mujoco_car.open_loop_response(steer=0.2, settle=2.0, hold=6.0)
    # A point ahead of the rear axle moves sideways in a turn: side speed = yaw rate * distance.
    assert np.isclose(response["side_speed_at_body_origin"], response["yaw_rate_times_offset"], rtol=0.05)
    assert 0.95 < response["yaw_rate"] / response["yaw_rate_model"] < 1.02
    assert 0.9 < response["speed_after_settle"] < 1.0


@needs_mujoco
def test_mujoco_car_follows_the_slalom(slalom):
    config = MpcConfig(**mujoco_car.UPSTREAM_MUJOCO_CONFIG)
    run = mujoco_car.run_mujoco(IterativeMpc(config=config), slalom, start_xy=(0.0, 0.0), point="rear")
    summary = run.summary()
    assert summary["reached"] and summary["solver_failures"] == 0
    assert summary["cte_rmse_m"] < 0.08


# ---------------------------------------------------------------- the results file


def test_results_file_holds_the_numbers_of_the_code():
    if not RESULTS.exists():
        pytest.skip("run experiments.py first")
    results = json.loads(RESULTS.read_text())
    car = model.Vehicle()
    assert np.isclose(results["E1_model"]["min_turn_radius_m"], car.min_turn_radius)
    x_bar, u_bar, dt = np.array([0.0, 0.0, 1.0, 0.0]), np.zeros(2), 0.2
    Ad, Bd, cd = model.linearize(x_bar, u_bar, dt, L)
    away = x_bar + np.array([0.0, 0.0, 0.0, np.radians(20.0)])
    error = np.hypot(*((Ad @ away + Bd @ u_bar + cd)[:2] - model.step(away, u_bar, dt, L)[:2]))
    assert np.isclose(results["E2_linearization"]["one_step_error_mm_by_heading_deg"]["20"], error * 1e3)
    # The exact error of this case, and the rule of thumb of the lesson: half of dt * v * angle^2.
    angle = np.radians(20.0)
    assert np.isclose(error, dt * 1.0 * np.hypot(1.0 - np.cos(angle), angle - np.sin(angle)), rtol=1e-9)
    assert np.isclose(error, 0.5 * dt * 1.0 * angle**2, rtol=0.01)
    assert results["E5_build_once"]["is_dpp"] is True
