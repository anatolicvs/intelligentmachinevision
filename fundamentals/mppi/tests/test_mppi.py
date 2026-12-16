"""Tests of the MPPI lesson.

Run from the repository root:
    pixi run --frozen -e pora python -m pytest -q fundamentals/mppi

Each test checks our code against an independent computation: SciPy, a plain loop, the
finite-horizon LQR and the QP of `fundamentals/closed_loop`, the car and the cost of
`fundamentals/iterative_mpc`, or the upstream controller in the submodule
third_party/python_simple_mppi. The upstream tests skip when the submodule is not present.
The JAX tests skip when JAX is not installed.
"""

import importlib.util
import json
import sys
from pathlib import Path as FilePath

import numpy as np
import pytest
from scipy.special import softmax

from fundamentals.closed_loop.lqr import lqr_discrete_finite
from fundamentals.iterative_mpc import model, scene
from fundamentals.iterative_mpc.controller import MpcConfig, objective
from fundamentals.iterative_mpc.path import reference, spline_path
from fundamentals.mppi import car as C
from fundamentals.mppi import core
from fundamentals.mppi.controller import CAR_CONFIG, CarMppi
from fundamentals.mppi.simulate import input_change_rms, run_mppi

HERE = FilePath(__file__).resolve().parents[1]
REPO = HERE.parents[1]
UPSTREAM = REPO / "third_party" / "python_simple_mppi" / "scripts"
RESULTS = HERE / "figures" / "mppi_results.json"
HAS_UPSTREAM = (UPSTREAM / "mppi_pendulum.py").exists()
needs_upstream = pytest.mark.skipif(not HAS_UPSTREAM, reason="needs the submodule third_party/python_simple_mppi")
HAS_JAX = importlib.util.find_spec("jax") is not None
needs_jax = pytest.mark.skipif(not HAS_JAX, reason="needs JAX")
CAR = C.CarProblem()


@pytest.fixture(scope="module")
def track():
    return spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)


@pytest.fixture(scope="module")
def upstream():
    """The upstream modules, loaded from the submodule without a display."""
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(UPSTREAM))
    try:
        import mppi_pathtracking
        import mppi_pendulum
    finally:
        sys.path.remove(str(UPSTREAM))
    return {"pendulum": mppi_pendulum, "pathtracking": mppi_pathtracking}


# ------------------------------------------------------------------ stage 4: the weights


def test_weights_sum_to_one_and_equal_the_softmax():
    costs = np.random.default_rng(0).uniform(0.0, 50.0, 400)
    for temperature in (0.1, 1.0, 30.0):
        weights = core.information_weights(costs, temperature)
        assert weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(weights >= 0.0)
        np.testing.assert_allclose(weights, softmax(-costs / temperature), rtol=1e-10, atol=1e-300)


def test_weights_survive_huge_costs():
    """A collision penalty of 1e10 must not give 0 / 0."""
    costs = np.array([3.0e10, 1.0e10 + 2.0, 1.0e10, 5.0e10])
    weights = core.information_weights(costs, 1.0)
    assert np.all(np.isfinite(weights))
    assert weights.sum() == pytest.approx(1.0)
    assert np.argmax(weights) == 2
    naive = np.exp(-costs / 1.0)
    assert naive.sum() == 0.0  # the form without the shift fails here


def test_low_temperature_picks_the_best_sample():
    rng = np.random.default_rng(1)
    plan, noise, costs = rng.normal(size=(6, 2)), rng.normal(size=(50, 6, 2)), rng.uniform(1.0, 9.0, 50)
    weights = core.information_weights(costs, 1e-6)
    best = int(np.argmin(costs))
    assert weights[best] == pytest.approx(1.0)
    np.testing.assert_allclose(core.weighted_update(plan, noise, weights), plan + noise[best], atol=1e-12)
    assert core.effective_samples(weights) == pytest.approx(1.0)


def test_high_temperature_gives_the_plain_mean():
    rng = np.random.default_rng(2)
    plan, noise, costs = rng.normal(size=(6, 2)), rng.normal(size=(50, 6, 2)), rng.uniform(1.0, 9.0, 50)
    weights = core.information_weights(costs, 1e12)
    np.testing.assert_allclose(weights, 1.0 / 50, rtol=1e-9)
    np.testing.assert_allclose(core.weighted_update(plan, noise, weights), plan + noise.mean(axis=0), atol=1e-9)
    assert core.effective_samples(weights) == pytest.approx(50.0, rel=1e-9)


def test_weight_ratio_follows_the_cost_difference():
    """Two rollouts with the cost difference d have the weight ratio exp(-d / temperature)."""
    weights = core.information_weights(np.array([4.0, 7.0, 5.0]), 2.0)
    assert weights[1] / weights[0] == pytest.approx(np.exp(-3.0 / 2.0))
    assert weights[2] / weights[0] == pytest.approx(np.exp(-1.0 / 2.0))


# ------------------------------------------------------------------ stage 1 and stage 5


def test_noise_has_the_asked_spread_and_follows_the_seed():
    sigma = (0.3, 0.1)
    one = core.sample_noise(np.random.default_rng(5), 4000, 25, sigma)
    two = core.sample_noise(np.random.default_rng(5), 4000, 25, sigma)
    other = core.sample_noise(np.random.default_rng(6), 4000, 25, sigma)
    assert one.shape == (4000, 25, 2)
    np.testing.assert_array_equal(one, two)
    assert not np.allclose(one, other)
    np.testing.assert_allclose(one.std(axis=(0, 1)), sigma, rtol=0.02)
    np.testing.assert_allclose(one.mean(axis=(0, 1)), 0.0, atol=0.005)


@pytest.mark.parametrize("exploration,samples", [(0.0, 10), (0.05, 500), (0.3, 7), (1.0, 4)])
def test_perturb_splits_the_samples_as_the_paper_does(exploration, samples):
    rng = np.random.default_rng(3)
    plan, noise = rng.normal(size=(5, 2)), rng.normal(size=(samples, 5, 2))
    tries = core.perturb(plan, noise, exploration)
    for k in range(samples):  # the rule of Algorithm 1: sample k stays near the plan when k < (1 - share) K
        expected = plan + noise[k] if k < (1.0 - exploration) * samples else noise[k]
        np.testing.assert_allclose(tries[k], expected, atol=1e-12)


@pytest.mark.parametrize("window", [1, 2, 3, 5, 10, 40])
def test_moving_average_equals_a_plain_loop(window):
    values = np.random.default_rng(4).normal(size=(20, 2))
    expected = np.empty_like(values)
    for t in range(20):
        lo, hi = max(0, t - window // 2), min(20, t + (window - 1) // 2 + 1)
        expected[t] = values[lo:hi].mean(axis=0)
    np.testing.assert_allclose(core.moving_average(values, window), expected, atol=1e-12)
    np.testing.assert_allclose(core.smoothing_matrix(20, window) @ values, expected, atol=1e-12)


def test_moving_average_keeps_a_constant_and_the_sum_of_weights():
    np.testing.assert_allclose(core.moving_average(np.full((12, 1), 3.5), 5), 3.5)
    np.testing.assert_allclose(core.smoothing_matrix(12, 5).sum(axis=1), 1.0)


@needs_upstream
@pytest.mark.parametrize("window,steps", [(5, 20), (10, 20), (10, 30), (4, 9)])
def test_moving_average_equals_upstream(upstream, window, steps):
    values = np.random.default_rng(7).normal(size=(steps, 2))
    controller = upstream["pathtracking"].MPPIControllerForPathTracking()
    expected = controller._moving_average_filter(xx=values.copy(), window_size=window)
    np.testing.assert_allclose(core.moving_average(values, window), expected, atol=1e-12)


def test_shift_drops_the_first_input_and_repeats_the_last():
    plan = np.arange(8.0).reshape(4, 2)
    np.testing.assert_array_equal(core.shift(plan), [[2, 3], [4, 5], [6, 7], [6, 7]])


def test_base_input_cost_equals_the_matrix_form():
    rng = np.random.default_rng(8)
    plan, tries, sigma, gamma = rng.normal(size=(6, 2)), rng.normal(size=(9, 6, 2)), (0.5, 0.2), 0.7
    inverse = np.linalg.inv(np.diag(np.square(sigma)))
    expected = [gamma * sum(plan[t] @ inverse @ tries[k, t] for t in range(6)) for k in range(9)]
    np.testing.assert_allclose(core.base_input_cost(plan, tries, sigma, gamma), expected, rtol=1e-12)
    assert core.MppiConfig(temperature=4.0, alpha=0.75).gamma == pytest.approx(1.0)


# ------------------------------------------------------------------ the cycle against upstream


def _pendulum_functions(controller, horizon):
    """Rollout and cost for `core.Mppi`, built from the model and the cost of the upstream controller."""

    def rollout(x0, tries):
        samples = tries.shape[0]
        states = np.empty((samples, horizon + 1, 2))
        states[:, 0] = x0
        applied = np.clip(tries, -controller.max_torque, controller.max_torque)
        for k in range(samples):
            x = np.array(x0, dtype=float)
            for t in range(horizon):
                x = controller._F(x, applied[k, t, 0])
                states[k, t + 1] = x
        return states, applied

    def cost(states, applied):
        return np.array([sum(controller._c(x) for x in one[1:]) + controller._phi(one[-1]) for one in states])

    return rollout, cost


@needs_upstream
def test_cycle_equals_the_upstream_pendulum_controller(upstream):
    """Same noise, same model, same cost: our cycle gives the plan of the upstream cycle."""
    module = upstream["pendulum"]
    samples, horizon = 60, 12
    settings = dict(horizon_step_T=horizon, number_of_samples_K=samples, param_exploration=0.1, param_lambda=0.5,
                    param_alpha=0.8, sigma=1.0, stage_cost_weight=np.array([1.0, 0.1]),
                    terminal_cost_weight=np.array([5.0, 0.5]))
    theirs = module.MPPIControllerForPendulum(**settings)
    config = core.MppiConfig(horizon=horizon, samples=samples, temperature=0.5, sigma=(1.0,), alpha=0.8,
                             exploration=0.1, smooth_window=5)
    ours = core.Mppi(config, *_pendulum_functions(theirs, horizon))
    state = np.array([np.pi, 0.0])
    for cycle in range(3):
        np.random.seed(100 + cycle)
        noise = np.random.normal(0.0, 1.0, (samples, horizon))  # the call of upstream `_calc_epsilon`
        np.random.seed(100 + cycle)
        their_input, their_sequence = theirs.calc_control_input(state)
        plan = ours.plan(state, noise=noise[:, :, None])
        # Upstream hands back its plan after the shift. Our `nominal` is the same thing.
        np.testing.assert_allclose(ours.nominal[:, 0], their_sequence, atol=1e-10)
        np.testing.assert_allclose(core.shift(plan.raw_inputs)[:, 0], their_sequence, atol=1e-10)
        # The input that upstream gives to the pendulum is the SECOND input of its new plan.
        assert their_input == pytest.approx(plan.raw_inputs[1, 0], abs=1e-10)
        assert abs(their_input - plan.raw_inputs[0, 0]) > 1e-3
        state = theirs._F(state, float(np.clip(their_input, -2.0, 2.0)))


@needs_upstream
def test_cycle_equals_the_upstream_path_tracking_controller(upstream):
    """Two inputs, a covariance with two different entries, exploration and the input cost."""
    module = upstream["pathtracking"]
    samples, horizon = 30, 12  # upstream needs a horizon that is not shorter than its window of 10
    ref_path = np.genfromtxt(UPSTREAM.parent / "data" / "ovalpath.csv", delimiter=",", skip_header=1)
    theirs = module.MPPIControllerForPathTracking(
        delta_t=0.1, max_steer_abs=10.0, max_accel_abs=50.0, ref_path=ref_path, horizon_step_T=horizon,
        number_of_samples_K=samples, param_exploration=0.05, param_lambda=100.0, param_alpha=0.98,
        sigma=np.array([[0.075, 0.0], [0.0, 2.0]]), visualize_optimal_traj=False, visualze_sampled_trajs=False)
    sigma = (np.sqrt(0.075), np.sqrt(2.0))  # upstream gives the covariance, we give the standard deviation

    def rollout(x0, tries):
        states = np.empty((tries.shape[0], horizon + 1, 4))
        states[:, 0] = x0
        for k in range(tries.shape[0]):
            x = np.array(x0, dtype=float)
            for t in range(horizon):
                x = theirs._F(x, tries[k, t])
                states[k, t + 1] = x
        return states, tries

    def cost(states, applied):
        return np.array([sum(theirs._c(x) for x in one[1:]) + theirs._phi(one[-1]) for one in states])

    config = core.MppiConfig(horizon=horizon, samples=samples, temperature=100.0, sigma=sigma, alpha=0.98,
                             exploration=0.05, smooth_window=10)
    ours = core.Mppi(config, rollout, cost)
    state = np.array([0.0, 1.0, 0.0, 3.0])
    for cycle in range(2):
        np.random.seed(7 + cycle)
        noise = np.random.multivariate_normal(np.zeros(2), np.diag(np.square(sigma)), (samples, horizon))
        np.random.seed(7 + cycle)
        their_input, their_sequence, _, _ = theirs.calc_control_input(state)
        their_input = np.array(their_input)
        plan = ours.plan(state, noise=noise)
        np.testing.assert_allclose(ours.nominal, their_sequence, atol=1e-9)
        np.testing.assert_allclose(their_input, plan.raw_inputs[1], atol=1e-9)  # the second input again


# ------------------------------------------------------------------ the optimum of a linear problem


def _double_integrator(horizon=10, dt=0.1):
    """Position and speed, input = acceleration. Cost: x'Qx for the steps 1 to T-1 and x'Qf x at step T."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.0], [dt]])
    Q, Qf = np.diag([1.0, 0.1]), np.diag([5.0, 1.0])

    def rollout(x0, tries):
        states = np.empty((tries.shape[0], horizon + 1, 2))
        states[:, 0] = x0
        for t in range(horizon):
            states[:, t + 1] = states[:, t] @ A.T + tries[:, t] @ B.T
        return states, tries

    def cost(states, applied):
        middle, last = states[:, 1:-1], states[:, -1]
        return np.einsum("kti,ij,ktj->k", middle, Q, middle) + np.einsum("ki,ij,kj->k", last, Qf, last)

    return A, B, Q, Qf, rollout, cost


def _lqr_inputs(A, B, Q, R, Qf, horizon, x0):
    gains, _ = lqr_discrete_finite(A, B, Q, R, Qf, horizon)
    x, inputs = np.array(x0, dtype=float), []
    for t in range(horizon):
        u = -gains[t] @ x
        inputs.append(u)
        x = A @ x + B @ u
    return np.array(inputs)


def _mppi_inputs(samples, seed, temperature=1.0, sigma=1.0, horizon=10, rounds=4):
    _, _, _, _, rollout, cost = _double_integrator(horizon)
    config = core.MppiConfig(horizon=horizon, samples=samples, temperature=temperature, sigma=(sigma,), alpha=0.0)
    mppi = core.Mppi(config, rollout, cost, seed=seed)
    for _ in range(rounds):  # the state does not move, so the plan stays in place: no shift
        plan = mppi.plan(np.array([1.0, 0.0]))
        mppi.nominal = plan.raw_inputs
    return plan.raw_inputs


def test_linear_system_mppi_approaches_the_lqr_optimum():
    """With alpha = 0 the target of MPPI is the minimum of cost + (lambda / 2) sum v' Sigma^-1 v.

    For a linear model and a quadratic cost this is an LQR problem with R = lambda / (2 sigma^2).
    The error of MPPI against the LQR inputs must fall as the number of samples grows.
    """
    temperature, sigma, horizon = 1.0, 1.0, 10
    A, B, Q, Qf, _, _ = _double_integrator(horizon)
    exact = _lqr_inputs(A, B, Q, np.array([[temperature / (2.0 * sigma**2)]]), Qf, horizon, [1.0, 0.0])
    errors = {samples: np.median([np.max(np.abs(_mppi_inputs(samples, seed) - exact)) for seed in range(5)])
              for samples in (100, 1000, 10000, 100000)}
    assert errors[100] > errors[1000] > errors[10000] > errors[100000]
    assert errors[100000] < 0.01
    assert errors[100000] < 0.25 * errors[1000]  # 100 times the samples: about a tenth of the error
    assert abs(exact[0, 0]) > 1.0  # the optimum is far from the zero plan that MPPI starts with


def test_linear_system_lqr_reference_equals_the_qp():
    """The LQR inputs that the test above uses are the solution of the QP of `closed_loop.mpc` too."""
    pytest.importorskip("cvxpy")
    from fundamentals.closed_loop.mpc import solve_mpc

    A, B, Q, Qf, _, _ = _double_integrator(10)
    R = np.array([[0.5]])
    exact = _lqr_inputs(A, B, Q, R, Qf, 10, [1.0, 0.0])
    _, qp_inputs, status = solve_mpc(np.array([1.0, 0.0]), A, B, Qf, Q, R, 10, 1e3, -1e3, 1e3)
    assert status == "optimal"
    np.testing.assert_allclose(qp_inputs, exact, atol=1e-5)


def test_temperature_and_noise_set_the_input_price():
    """Half the temperature at the same noise halves R. So MPPI must land on the LQR inputs of that R."""
    A, B, Q, Qf, _, _ = _double_integrator(10)
    cheap = _lqr_inputs(A, B, Q, np.array([[0.25]]), Qf, 10, [1.0, 0.0])
    dear = _lqr_inputs(A, B, Q, np.array([[0.5]]), Qf, 10, [1.0, 0.0])
    got = np.mean([_mppi_inputs(100000, seed, temperature=0.5) for seed in range(3)], axis=0)
    assert np.max(np.abs(got - cheap)) < 0.02
    assert np.max(np.abs(got - dear)) > 0.1


# ------------------------------------------------------------------ the car: model and cost


def test_car_defaults_are_the_numbers_of_the_mpc_lesson():
    assert C.CarProblem.from_mpc(model.Vehicle(), MpcConfig()) == C.CarProblem()
    assert CAR_CONFIG.horizon == MpcConfig().horizon
    assert CAR.clearance == pytest.approx(0.23)
    assert CAR.track_inner == pytest.approx(0.57)


def test_bicycle_step_equals_the_model_of_the_mpc_lesson():
    rng = np.random.default_rng(10)
    states = rng.uniform(-2.0, 2.0, (50, 4))
    inputs = rng.uniform(-0.38, 0.38, (50, 2))
    expected = np.array([model.step(x, u, CAR.dt, CAR.wheelbase) for x, u in zip(states, inputs)])
    np.testing.assert_allclose(C.bicycle_step(np, states, inputs, CAR), expected, atol=1e-13)


def test_rollout_inside_the_limits_equals_the_model_rollout():
    rng = np.random.default_rng(11)
    tries = np.cumsum(rng.uniform(-0.02, 0.02, (8, 25, 2)), axis=1)  # slow changes: no limit acts
    x0 = np.array([0.3, -0.2, 0.8, 0.4])
    states, applied = C.rollout(CAR, x0, tries, np.zeros(2))
    np.testing.assert_array_equal(applied, tries)
    for k in range(8):
        np.testing.assert_allclose(states[k].T, model.rollout(x0, tries[k].T, CAR.dt, CAR.wheelbase), atol=1e-12)


def test_each_rollout_keeps_the_limits_of_the_car():
    rng = np.random.default_rng(12)
    tries = rng.normal(0.0, 3.0, (300, 25, 2))  # far outside the limits
    u_last = np.array([0.4, -0.1])
    _, applied = C.rollout(CAR, np.array([0.0, 0.0, 1.0, 0.0]), tries, u_last)
    assert np.all(np.abs(applied[..., 0]) <= CAR.max_acc + 1e-12)
    assert np.all(np.abs(applied[..., 1]) <= CAR.max_steer + 1e-12)
    change = np.diff(np.concatenate((np.broadcast_to(u_last, (300, 1, 2)), applied), axis=1), axis=1)
    assert np.all(np.abs(change[..., 0]) <= CAR.max_d_acc * CAR.dt + 1e-12)
    assert np.all(np.abs(change[..., 1]) <= CAR.max_d_steer * CAR.dt + 1e-12)
    assert np.max(np.abs(change[..., 1])) == pytest.approx(CAR.max_d_steer * CAR.dt)  # the limit acts


def test_cost_equals_the_objective_of_the_mpc_lesson(track):
    """Tracking + inputs + rates is the number that `controller.objective` gives for the same rollout."""
    rng = np.random.default_rng(13)
    state = np.array([2.0, 0.2, 0.9, 0.1])
    ref, _ = reference(track, state, 1.0, 25, CAR.dt)
    tries = np.cumsum(rng.normal(0.0, 0.03, (6, 25, 2)), axis=1)
    u_last = np.array([0.1, -0.05])
    states, applied = C.rollout(CAR, state, tries, u_last)
    parts = C.cost_terms(np, CAR, states, applied, ref, u_last, C.NO_OBSTACLES, C.NO_MASK)
    total = C.total_cost(np, CAR, states, applied, ref, u_last, C.NO_OBSTACLES, C.NO_MASK)
    for k in range(6):
        expected = objective(MpcConfig(), states[k].T, applied[k].T, ref, u_last)
        assert parts["tracking"][k] + parts["inputs"][k] + parts["rates"][k] == pytest.approx(expected, rel=1e-12)
        assert total[k] == pytest.approx(expected + CAR.penalty * (parts["lane"][k] + parts["speed"][k]), rel=1e-12)


def test_penalties_count_meters():
    """A straight reference along x. One rollout drives beside it, one drives through an obstacle."""
    steps = 6
    ref = np.vstack((np.arange(steps) * 0.2, np.zeros(steps), np.ones(steps), np.zeros(steps)))
    states = np.zeros((2, steps, 4))
    states[..., 0] = ref[0]
    states[..., 2] = 1.0
    states[0, :, 1] = CAR.track_inner + 0.1  # 0.1 m outside the lane at each step
    applied = np.zeros((2, steps - 1, 2))
    obstacle = np.array([[0.6, 0.0, 0.3, 0.0, 0.0]])  # on the reference, at step 3
    parts = C.cost_terms(np, CAR, states, applied, ref, np.zeros(2), obstacle, np.ones(1))
    assert parts["lane"][0] == pytest.approx(0.1 * (steps - 1))
    assert parts["lane"][1] == 0.0
    distance = np.abs(ref[0, 1:] - 0.6)  # rollout 1 drives on the reference
    assert parts["obstacle"][1] == pytest.approx(np.maximum(0.3 + CAR.clearance - distance, 0.0).sum())
    assert parts["obstacle"][1] > 0.5
    off = C.cost_terms(np, CAR, states, applied, ref, np.zeros(2), obstacle, np.zeros(1))
    assert off["obstacle"][1] == 0.0  # the mask switches the obstacle off
    moving = np.array([[0.6, 0.0, 0.3, 5.0, 0.0]])  # it leaves faster than the car follows
    away = C.cost_terms(np, CAR, states, applied, ref, np.zeros(2), moving, np.ones(1))
    assert away["obstacle"][1] < parts["obstacle"][1]
    states[1, :, 2] = CAR.max_speed + 0.2
    fast = C.cost_terms(np, CAR, states, applied, ref, np.zeros(2), obstacle, np.ones(1))
    assert fast["speed"][1] == pytest.approx(0.2 * (steps - 1))


def test_pack_obstacles_has_a_fixed_size():
    table, mask = C.pack_obstacles([(1.0, 2.0, 0.3, 0.1, 0.0)], slots=3)
    assert table.shape == (3, 5) and mask.tolist() == [1.0, 0.0, 0.0]
    assert table[0].tolist() == [1.0, 2.0, 0.3, 0.1, 0.0]
    table, mask = C.pack_obstacles(None, slots=1)
    assert mask.tolist() == [0.0]


# ------------------------------------------------------------------ the car: one cycle and the closed loop


def _one_cycle_cost(samples, seed, track):
    mppi = CarMppi(samples=samples, seed=seed)
    state = np.array(scene.START)
    ref, _ = reference(track, state, 1.0, mppi.horizon, mppi.dt)
    return mppi.plan(state, ref).cost


def test_plan_is_a_true_rollout_and_its_cost_is_the_cost_function(track):
    mppi = CarMppi(samples=200, seed=3)
    state = np.array(scene.START)
    ref, _ = reference(track, state, 1.0, mppi.horizon, mppi.dt)
    plan = mppi.plan(state, ref, keep_samples=True)
    np.testing.assert_allclose(plan.states.T, model.rollout(state, plan.inputs.T, CAR.dt, CAR.wheelbase), atol=1e-12)
    parts = C.cost_terms(np, CAR, plan.states, plan.inputs, ref, np.zeros(2), C.NO_OBSTACLES, C.NO_MASK)
    expected = objective(MpcConfig(), plan.states.T, plan.inputs.T, ref, np.zeros(2))
    assert plan.cost == pytest.approx(expected + CAR.penalty * float(parts["lane"] + parts["speed"]), rel=1e-9)
    assert plan.weights.sum() == pytest.approx(1.0)
    assert plan.sample_states.shape == (200, 26, 4)
    np.testing.assert_array_equal(mppi.last_input, plan.inputs[0])


def test_more_samples_give_a_cheaper_plan(track):
    few = np.mean([_one_cycle_cost(20, seed, track) for seed in range(8)])
    many = np.mean([_one_cycle_cost(2000, seed, track) for seed in range(8)])
    assert many < few


def test_commit_false_changes_nothing(track):
    mppi = CarMppi(samples=100, seed=1)
    state = np.array(scene.START)
    ref, _ = reference(track, state, 1.0, mppi.horizon, mppi.dt)
    mppi.plan(state, ref)
    nominal, last = mppi.engine.nominal.copy(), mppi.last_input.copy()
    mppi.plan(state, ref, commit=False)
    np.testing.assert_array_equal(mppi.engine.nominal, nominal)
    np.testing.assert_array_equal(mppi.last_input, last)


@pytest.fixture(scope="module")
def lap(track):
    return run_mppi(CarMppi(samples=300, seed=0), track)


def test_closed_loop_reaches_the_goal(lap):
    summary = lap.summary()
    assert summary["reached"]
    assert summary["cte_rmse_m"] < 0.25
    assert summary["plan_gap_max_m"] == 0.0  # the plan is a rollout of the true model
    assert np.all(np.abs(lap.inputs[0]) <= CAR.max_acc + 1e-9)
    assert np.all(np.abs(lap.inputs[1]) <= CAR.max_steer + 1e-9)
    change = np.diff(np.hstack((np.zeros((2, 1)), lap.inputs)), axis=1)
    assert np.all(np.abs(change[0]) <= CAR.max_d_acc * CAR.dt + 1e-9)
    assert np.all(np.abs(change[1]) <= CAR.max_d_steer * CAR.dt + 1e-9)
    assert np.all(input_change_rms(lap) > 0.0)


def test_same_seed_gives_the_same_run(track, lap):
    again = run_mppi(CarMppi(samples=300, seed=0), track)
    np.testing.assert_array_equal(again.states, lap.states)
    np.testing.assert_array_equal(again.inputs, lap.inputs)
    other = run_mppi(CarMppi(samples=300, seed=1), track, max_time=4.0)
    assert not np.allclose(other.inputs, lap.inputs[:, : other.inputs.shape[1]])


def test_obstacle_run_does_not_touch_an_obstacle(track):
    run = run_mppi(CarMppi(samples=1000, seed=0), track, obstacles=scene.OBSTACLES, max_time=30.0, keep_plans=True,
                   keep_samples=True)
    assert run.summary()["min_clearance_m"] > 0.0
    assert len(run.plans) == len(run.t) == len(run.extra["fans"])
    fan = run.extra["fans"][0]
    assert fan["xy"].shape == (1000, 26, 2) and fan["weights"].sum() == pytest.approx(1.0)


# ------------------------------------------------------------------ JAX


@pytest.fixture(scope="module")
def jax64():
    """JAX with 64-bit numbers, so that it must give the NumPy result to many digits."""
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


@needs_jax
def test_jax_rollout_equals_the_numpy_rollout(jax64):
    import jax.numpy as jnp

    from fundamentals.mppi.core_jax import rollout_one

    rng = np.random.default_rng(20)
    tries = rng.normal(0.0, 0.5, (5, 25, 2))
    x0, u_last = np.array([0.1, 0.2, 0.7, -0.3]), np.array([0.2, 0.05])
    states, applied = C.rollout(CAR, x0, tries, u_last)
    for k in range(5):
        got_states, got_applied = rollout_one(CAR, jnp.asarray(x0), jnp.asarray(tries[k]), jnp.asarray(u_last))
        np.testing.assert_allclose(np.asarray(got_states), states[k], atol=1e-12)
        np.testing.assert_allclose(np.asarray(got_applied), applied[k], atol=1e-12)


@needs_jax
def test_jax_cycle_equals_the_numpy_cycle(jax64, track):
    """Three cycles with the same noise, with an obstacle, exploration, smoothing and the input cost."""
    changes = dict(samples=256, exploration=0.1, alpha=0.9, smooth_window=5)
    numpy_mppi = CarMppi(backend="numpy", **changes)
    jax_mppi = CarMppi(backend="jax", **changes)
    rng = np.random.default_rng(21)
    state = np.array([2.6, 0.25, 0.9, 0.05])
    obstacle = [(3.6, 0.2, 0.3, 0.1, 0.0)]
    for _ in range(3):
        ref, _ = reference(track, state, 1.0, 25, CAR.dt)
        noise = core.sample_noise(rng, 256, 25, CAR_CONFIG.sigma)
        a = numpy_mppi.plan(state, ref, obstacle, noise=noise)
        b = jax_mppi.plan(state, ref, obstacle, noise=noise)
        np.testing.assert_allclose(b.inputs, a.inputs, atol=1e-9)
        np.testing.assert_allclose(b.states, a.states, atol=1e-9)
        np.testing.assert_allclose(b.raw_inputs, a.raw_inputs, atol=1e-9)
        np.testing.assert_allclose(np.asarray(b.costs), a.costs, rtol=1e-9)
        np.testing.assert_allclose(np.asarray(b.weights), a.weights, atol=1e-10)
        assert b.cost == pytest.approx(a.cost, rel=1e-9)
        np.testing.assert_allclose(np.asarray(jax_mppi.engine.nominal), numpy_mppi.engine.nominal, atol=1e-9)
        state = model.step(state, a.inputs[0], CAR.dt, CAR.wheelbase)
    assert a.costs.max() > CAR.penalty * 0.01  # some rollouts entered the safety distance


@needs_jax
def test_jax_draws_its_own_noise_and_follows_the_seed(jax64, track):
    state = np.array(scene.START)
    ref, _ = reference(track, state, 1.0, 25, CAR.dt)
    plans = [CarMppi(backend="jax", samples=400, seed=seed, keep=16).plan(state, ref, keep_samples=True)
             for seed in (4, 4, 5)]
    np.testing.assert_array_equal(plans[0].inputs, plans[1].inputs)
    assert not np.allclose(plans[0].inputs, plans[2].inputs)
    assert plans[0].sample_states.shape == (16, 26, 4)
    assert float(np.asarray(plans[0].weights).sum()) == pytest.approx(1.0)


@needs_jax
def test_jax_closed_loop_reaches_the_goal(jax64, track):
    run = run_mppi(CarMppi(backend="jax", samples=300, seed=0), track)
    summary = run.summary()
    assert summary["reached"] and summary["cte_rmse_m"] < 0.25


# ------------------------------------------------------------------ the results file and the notebook


def test_results_file_holds_the_numbers_of_the_lesson():
    if not RESULTS.exists():
        pytest.skip("run `python -m fundamentals.mppi.experiments` first")
    results = json.loads(RESULTS.read_text())
    for key in ("meta", "E1_weights", "E2_lqr", "E3_samples", "E4_comparison", "E5_obstacles", "E6_timing"):
        assert key in results, key


def test_notebook_carries_the_current_code():
    """The notebook writes the lesson code to files. This code must be the code of the repository."""
    from fundamentals.mppi import build_notebook

    stale = build_notebook.stale_files()
    assert not stale, f"run `python -m fundamentals.mppi.build_notebook`; changed: {stale}"


def test_notebook_reads_as_a_demo_with_hidden_plumbing():
    """The public notebook: no lesson labels, no em dash, plumbing hidden on Kaggle, checks in an appendix."""
    from fundamentals.mppi import build_notebook

    notebook = build_notebook.build()
    text = build_notebook.markdown()
    for label in ("**Do.**", "**Observe.**", "**Analogy.**", "Teach back", "Gap check", "—", "__FULL__", "__QUICK__"):
        assert label not in text, label
    assert "## Appendix: checks" in text
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith(("%%writefile", "from pathlib import Path\n\nPACKAGES")):
            assert cell["metadata"].get("_kg_hide-input") and cell["metadata"].get("_kg_hide-output"), source[:60]
