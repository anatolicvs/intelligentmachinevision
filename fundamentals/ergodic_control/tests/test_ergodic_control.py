"""Tests of the ergodic-control lesson. Each test checks one statement of the paper or of the lesson.

Paper: research/ergodic_control_2609.13295.pdf (arXiv 2609.13295). Equation numbers are those of the paper.

Run (from the repository root):
    /data/dust/group/it/crystalsfirst/aytac/ergodic/venv/bin/python -m pytest -q fundamentals/ergodic_control
    pixi run --frozen -e pora fund-test          # the tests need NumPy, SciPy and Matplotlib only
"""

import json

import numpy as np
import pytest
from scipy import integrate

from fundamentals.closed_loop import systems as cl_systems
from fundamentals.ergodic_control import baselines, hedac, maps, metric, search, smc, systems, trajopt

SYSTEM_NAMES = ["single_integrator", "double_integrator", "lime_diff_drive"]


def mixture_problem(seed=0, num_k=10):
    ws = maps.empty_room()
    basis = metric.FourierBasis(ws.grid.lower, ws.grid.upper, num_k)
    mix = maps.random_mixture(np.random.default_rng(seed), ws.grid.lower, ws.grid.upper)
    density = maps.density_on_grid(ws, mix.pdf)
    points = ws.grid.centers().reshape(-1, 2)
    c = basis.coefficients_from_values(points, density.ravel(), ws.grid.cell_area)
    return ws, basis, mix, density, points, c


# --- (a) the Fourier ergodic metric, equations (4.1) to (4.7) -------------------------------------------

def test_basis_functions_are_orthonormal():
    """Page 44: h_k of (4.2) makes the L2 norm of f_k equal to 1. Different k are orthogonal."""
    basis = metric.FourierBasis([0.0, -1.0], [3.0, 1.0], num_k=5)
    points, volume = basis.grid(120)
    values = basis.eval(points)
    gram = values.T @ values * volume
    assert np.allclose(gram, np.eye(basis.n_coefficients), atol=1e-9)


def test_weights_follow_equation_4_7():
    basis = metric.FourierBasis([0.0, 0.0], [1.0, 1.0], num_k=4)
    k = np.array([2, 3])
    index = int(np.nonzero((basis.k == k).all(axis=1))[0][0])
    assert np.isclose(basis.lam[index], (1.0 + 4.0 + 9.0) ** (-1.5))
    assert basis.lam[0] == 1.0 and np.all(np.diff(np.sort(basis.lam)[::-1]) <= 0.0)


def test_gradient_of_the_basis_matches_finite_differences():
    basis = metric.FourierBasis([-2.0, -2.5], [4.0, 2.5], num_k=6)
    x = np.array([0.7, -1.1])
    eps = 1e-6
    numeric = np.stack([(basis.eval(x + eps * e) - basis.eval(x - eps * e)) / (2 * eps) for e in np.eye(2)], axis=1)
    assert np.allclose(basis.grad(x), numeric, atol=1e-7)


def test_uniform_density_has_one_coefficient():
    basis = metric.FourierBasis([0.0, 0.0], [6.0, 5.0], num_k=6)
    numeric = basis.coefficients_from_density(lambda p: np.ones(len(p)), n=60)
    assert np.allclose(numeric, basis.uniform_coefficients(), atol=1e-12)
    assert np.isclose(numeric[0], 1.0 / np.sqrt(30.0))


def test_target_coefficients_match_a_brute_force_integral():
    """(4.3): c_k = integral of f_k q. The grid sum must equal an adaptive SciPy double integral."""
    lower, upper = np.array([0.0, 0.0]), np.array([2.0, 1.0])
    basis = metric.FourierBasis(lower, upper, num_k=5)
    mix = maps.GaussianMixture(np.array([[0.6, 0.4], [1.4, 0.7]]),
                               np.array([0.03 * np.eye(2), [[0.04, 0.01], [0.01, 0.02]]]), np.array([0.4, 0.6]))
    mass = integrate.dblquad(lambda y, x: mix.pdf(np.array([x, y])), 0.0, 2.0, 0.0, 1.0, epsabs=1e-10)[0]
    grid_c = basis.coefficients_from_density(mix.pdf, n=200)
    for index in (0, 1, 7, 12, 24):
        k = basis.k[index]

        def integrand(y, x, k=k, index=index):
            f = np.cos(k[0] * np.pi * x / 2.0) * np.cos(k[1] * np.pi * y / 1.0) / basis.hk[index]
            return f * mix.pdf(np.array([x, y])) / mass

        brute = integrate.dblquad(integrand, 0.0, 2.0, 0.0, 1.0, epsabs=1e-10)[0]
        assert abs(grid_c[index] - brute) < 2e-4, (index, grid_c[index], brute)


def test_trajectory_metric_matches_a_brute_force_time_integral():
    """(4.6) and (4.7): time integrals by SciPy quad and plain loops give the same metric as the fast code."""
    lower, upper = np.array([0.0, 0.0]), np.array([2.0, 1.0])
    basis = metric.FourierBasis(lower, upper, num_k=4)
    horizon = 7.0

    def path(t):
        return np.array([1.0 + 0.9 * np.sin(1.3 * t), 0.5 + 0.4 * np.cos(2.1 * t + 0.3)])

    c = basis.coefficients_from_density(lambda p: 1.0 + p[:, 0] * p[:, 1], n=100)
    brute = 0.0
    for index in range(basis.n_coefficients):
        k = basis.k[index]

        def f_of_t(t, k=k, index=index):
            x, y = path(t)
            return np.cos(k[0] * np.pi * x / 2.0) * np.cos(k[1] * np.pi * y / 1.0) / basis.hk[index]

        phi = integrate.quad(f_of_t, 0.0, horizon, limit=200)[0] / horizon
        brute += (1.0 + k[0] ** 2 + k[1] ** 2) ** (-1.5) * (phi - c[index]) ** 2
    steps = 70_000
    times = (np.arange(steps) + 0.5) * horizon / steps
    fast = basis.trajectory_metric(np.array([path(t) for t in times]), c)
    assert np.isclose(fast, brute, rtol=1e-6)


def test_metric_is_near_zero_for_a_long_uniform_random_trajectory():
    """Section 3.2.3: time averages equal space averages. Uniform random points fit the uniform density."""
    basis = metric.FourierBasis([0.0, 0.0], [1.0, 1.0], num_k=10)
    c = basis.uniform_coefficients()
    n = 50_000
    long_runs = [basis.trajectory_metric(np.random.default_rng(seed).uniform(size=(n, 2)), c) for seed in range(16)]
    short_run = basis.trajectory_metric(np.random.default_rng(0).uniform(size=(100, 2)), c)
    theory = (basis.lam.sum() - 1.0) / n                  # sum over k != 0 of lam_k / N on the unit square
    assert max(long_runs) < 5e-4                          # near zero (a robot that stands still: about 1)
    assert np.isclose(np.mean(long_runs), theory, rtol=0.35)
    assert short_run > 50.0 * np.mean(long_runs)


def test_metric_of_independent_samples_falls_as_one_over_n():
    """E[D] = sum(lam Var f) / N (ours): D has slope -1 in N, so the distance sqrt(D) falls as 1/sqrt(N)."""
    ws, basis, mix, density, points, c = mixture_problem(seed=3)
    counts = np.array([100, 400, 1600, 6400])
    probability = density.ravel() * ws.grid.cell_area
    means = []
    for n in counts:
        values = []
        for seed in range(100):
            rng = np.random.default_rng(seed)
            cells = rng.choice(len(points), size=n, p=probability)
            samples = points[cells] + rng.uniform(-0.5, 0.5, size=(n, 2)) * ws.grid.resolution
            values.append(basis.trajectory_metric(samples, c))
        means.append(np.mean(values))
    slope = np.polyfit(np.log(counts), np.log(means), 1)[0]
    assert -1.1 < slope < -0.9                            # D ~ 1/N, so sqrt(D) ~ 1/sqrt(N)
    theory = basis.iid_expected_metric(points, density.ravel(), ws.grid.cell_area, counts)
    assert np.allclose(means, theory, rtol=0.25)


def test_the_time_order_of_the_points_does_not_matter():
    """Page 32, permutation invariance: the metric sees where the robot was, not when."""
    _, basis, _, _, _, c = mixture_problem()
    rng = np.random.default_rng(1)
    points = rng.uniform(basis.lower, basis.upper, size=(500, 2))
    assert np.isclose(basis.trajectory_metric(points, c), basis.trajectory_metric(rng.permutation(points), c))


def test_normalized_metric_does_not_depend_on_the_room_size():
    """Ours: area * D equals the metric of the same problem on the unit square."""
    unit = metric.FourierBasis([0.0, 0.0], [1.0, 1.0], num_k=8)
    room = metric.FourierBasis([-2.0, -2.5], [4.0, 2.5], num_k=8)
    rng = np.random.default_rng(0)
    u = rng.uniform(size=(300, 2))
    density = lambda p: 1.0 + np.sin(3.0 * p[:, 0]) * p[:, 1]                          # noqa: E731
    c_unit = unit.coefficients_from_density(density, n=80)
    c_room = room.coefficients_from_density(lambda p: density((p - room.lower) / room.size), n=80)
    d_unit = unit.trajectory_metric(u, c_unit, normalized=True)
    d_room = room.trajectory_metric(room.lower + u * room.size, c_room, normalized=True)
    assert np.isclose(d_unit, d_room, rtol=1e-9)


def test_more_coefficients_rebuild_the_density_better():
    """(4.4) and Figure 4.2: the reconstruction converges as the number of coefficients grows."""
    ws, _, _, density, points, _ = mixture_problem()
    errors = []
    for num_k in (5, 10, 20):
        basis = metric.FourierBasis(ws.grid.lower, ws.grid.upper, num_k)
        c = basis.coefficients_from_values(points, density.ravel(), ws.grid.cell_area)
        errors.append(np.linalg.norm(basis.reconstruct(c, points) - density.ravel()))
    assert errors[0] > 2.0 * errors[1] > 4.0 * errors[2]


def test_metric_gradient_matches_finite_differences():
    """(4.55), (4.56): the gradient of D for one trajectory point."""
    _, basis, _, _, _, c = mixture_problem()
    rng = np.random.default_rng(2)
    points = rng.uniform(basis.lower, basis.upper, size=(40, 2))
    value, grad = basis.metric_gradient(points, c, normalized=True)
    assert np.isclose(value, basis.trajectory_metric(points, c, normalized=True))
    for t, i in ((0, 0), (17, 1), (39, 0)):
        shift = np.zeros_like(points)
        shift[t, i] = 1e-6
        numeric = (basis.trajectory_metric(points + shift, c, True) - basis.trajectory_metric(points - shift, c, True)) / 2e-6
        assert np.isclose(grad[t, i], numeric, rtol=1e-5, atol=1e-9)


def test_running_average_of_4_77_equals_the_batch_average_of_4_72():
    _, basis, _, _, _, _ = mixture_problem()
    points = np.random.default_rng(0).uniform(basis.lower, basis.upper, size=(50, 2))
    stats = metric.CoverageStatistics(basis)
    for p in points:
        phi = stats.add(p, 0.2)
    assert np.allclose(phi, basis.trajectory_coefficients(points))
    assert np.allclose(basis.running_coefficients(points)[-1], phi)


# --- the robot models ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", SYSTEM_NAMES)
def test_jacobians_match_the_finite_differences_of_closed_loop(name):
    """The analytic A and B equal `fundamentals.closed_loop.systems.linearize` of the Euler step."""
    system = systems.make_system(name)
    rng = np.random.default_rng(0)
    x, u, dt = rng.normal(size=system.n), 0.2 * rng.normal(size=system.m), 0.2
    A, B = system.jacobians(x, u, dt)
    A_num, B_num = cl_systems.linearize(lambda xx, uu: cl_systems.euler_step(system.f, xx, uu, dt), x, u)
    assert np.allclose(A, A_num, atol=1e-7) and np.allclose(B, B_num, atol=1e-7)


def test_lime_command_respects_the_limits_of_lime_lab():
    constants, kinematics, _ = maps.lime_modules()
    system = systems.LimeDiffDrive()
    v, w = system.clip(np.zeros(3), np.array([5.0, -9.0]))
    left, right = kinematics.diff_drive_inverse(v, w)
    assert abs(v) <= constants.MAX_LINEAR_SPEED + 1e-9 and abs(w) <= constants.MAX_ANGULAR_SPEED + 1e-9
    assert max(abs(left), abs(right)) <= constants.MAX_WHEEL_SPEED + 1e-9
    assert np.allclose(system.clip(np.zeros(3), np.array([0.2, 0.5])), [0.2, 0.5])        # inside the limits: no change


def test_lime_room_keeps_the_robot_radius_from_each_obstacle():
    """The free cells come from `tsdf_mapping.esdf.cost_map`: cost 254 inside the robot radius of 0.21 m."""
    constants, _, _ = maps.lime_modules()
    ws = maps.lime_room()
    assert ws.grid.shape == (108, 128) and ws.grid.resolution == 0.05
    assert ws.distance[ws.free].min() > constants.ROBOT_RADIUS
    for name, cx, cy, *_ in constants.OBSTACLES:
        assert ws.occupied[ws.grid.cell((cx, cy))], name
        assert not ws.is_free((cx, cy))
    assert ws.is_free((0.0, 0.0))


# --- (b) the closed-form controller SMC, equations (4.73) to (4.77) --------------------------------------

def test_smc_control_points_along_minus_b_with_full_speed():
    """(4.73): u = -u_max B / |B|."""
    _, basis, _, _, _, c = mixture_problem()
    system = systems.SingleIntegrator()
    x = np.array([1.0, -0.5])
    reference = smc.SmcController(basis, c, system, dt=0.2)
    B = reference.descent_vector(x)
    u = smc.SmcController(basis, c, system, dt=0.2).control(0, x)
    assert np.isclose(np.linalg.norm(u), system.v_max)
    assert np.allclose(u, -system.v_max * B / np.linalg.norm(B))


def test_smc_double_integrator_law_uses_the_velocity():
    """(4.76): u = -u_max (c v + B) / |c v + B|. A large c makes the law a brake."""
    _, basis, _, _, _, c = mixture_problem()
    system = systems.DoubleIntegrator()
    x = np.array([1.0, -0.5, 0.3, 0.0])
    u = smc.SmcController(basis, c, system, dt=0.2, damping=1e6).control(0, x)
    assert np.allclose(u, [-system.a_max, 0.0], atol=1e-3)


@pytest.mark.parametrize("name,limit", [("single_integrator", 0.03), ("double_integrator", 0.05),
                                        ("lime_diff_drive", 0.05)])
def test_smc_makes_the_path_ergodic(name, limit):
    """After 180 s the metric is below `limit`; a robot that does not move has a metric above 0.4."""
    ws, basis, _, _, _, c = mixture_problem()
    system = systems.make_system(name)
    x0 = system.initial_state((0.0, 0.0), 0.3)
    rollout = systems.simulate(system, smc.SmcController(basis, c, system, 0.2, damping=0.1), x0, 900, 0.2,
                               lower=ws.grid.lower, upper=ws.grid.upper)
    still = basis.trajectory_metric(np.tile(x0[:2], (900, 1)), c, normalized=True)
    final = basis.trajectory_metric(rollout.positions, c, normalized=True)
    assert still > 0.4 and final < limit
    assert np.all(rollout.positions >= ws.grid.lower) and np.all(rollout.positions <= ws.grid.upper)
    assert rollout.blocked_steps < 0.05 * 900


# --- (c) trajectory optimization with iLQR, equations (4.49) to (4.56) -----------------------------------

def small_plan(name, steps=150, dt=0.4, seed=0):
    _, basis, _, _, _, c = mixture_problem(seed)
    system = systems.make_system(name)
    x0 = system.initial_state((0.0, 0.0), 0.3)
    u0 = trajopt.initial_controls(system, x0, steps, dt, target=(1.0, 0.0))
    return basis, c, system, x0, u0, trajopt.ErgodicCost(basis, c, system, dt, w_limit=5.0)


@pytest.mark.parametrize("name", SYSTEM_NAMES)
def test_lqr_step_is_a_descent_direction(name):
    """Page 61: the solution of (4.54) is a descent direction. Its slope equals the change of J for a small step."""
    _, _, system, x0, u0, cost = small_plan(name)
    xs = trajopt.rollout(system, x0, u0, cost.dt)
    J, _, a, b = cost.value_and_gradients(xs, u0)
    v, _, slope = trajopt.descent_direction(system, xs, u0, a, b, cost.dt, q_z=1e-3, r_v=1e-3)
    assert slope < 0.0
    eps = 1e-5
    numeric = (cost.value(trajopt.rollout(system, x0, u0 + eps * v, cost.dt), u0 + eps * v) - J) / eps
    assert np.isclose(numeric, slope, rtol=0.02)


def test_descent_direction_solves_the_lqr_problem_4_54():
    """Our use of `closed_loop.lqr.lqr_affine` gives the minimizer of (4.54): compare with a dense solve."""
    _, _, system, x0, u0, cost = small_plan("lime_diff_drive", steps=6)
    u0 = u0 + 0.1
    xs = trajopt.rollout(system, x0, u0, cost.dt)
    _, _, a, b = cost.value_and_gradients(xs, u0)
    q_z, r_v = 0.05, 0.02
    v, z, _ = trajopt.descent_direction(system, xs, u0, a, b, cost.dt, q_z, r_v)
    steps, n, m = 6, system.n, system.m
    G = np.zeros(((steps + 1) * n, steps * m))                    # z = G v, from z_{t+1} = A_t z_t + B_t v_t
    for j in range(steps * m):
        unit = np.zeros(steps * m)
        unit[j] = 1.0
        zz = np.zeros((steps + 1, n))
        for t in range(steps):
            A, B = system.jacobians(xs[t], u0[t], cost.dt)
            zz[t + 1] = A @ zz[t] + B @ unit.reshape(steps, m)[t]
        G[:, j] = zz.ravel()
    hessian = 2.0 * q_z * G.T @ G + 2.0 * r_v * np.eye(steps * m)
    dense = np.linalg.solve(hessian, -(G.T @ a.ravel() + b.ravel()))
    assert np.allclose(v.ravel(), dense, atol=1e-9)
    assert np.allclose(z.ravel(), G @ dense, atol=1e-9)


@pytest.mark.parametrize("name", SYSTEM_NAMES)
def test_ilqr_lowers_the_cost_at_each_iteration(name):
    _, _, system, x0, u0, cost = small_plan(name)
    result = trajopt.ergodic_ilqr(cost, x0, u0, max_iters=25)
    assert result.iterations >= 5
    assert np.all(np.diff(result.costs) < 0.0)                        # the line search accepts descent only
    assert result.metrics[-1] < 0.25 * result.metrics[0]


def test_plan_tracker_keeps_the_robot_on_the_plan():
    """A plan that is replayed without feedback drifts when the first command is disturbed. Feedback fixes it."""
    basis, c, system, x0, u0, cost = small_plan("double_integrator")
    plan = trajopt.ergodic_ilqr(cost, x0, u0, max_iters=20)
    disturbed = x0 + np.array([0.0, 0.0, 0.15, -0.1])                 # a wrong start velocity

    class Replay:
        def control(self, k, x):
            return plan.controls[k]

    lower, upper = basis.lower - 5.0, basis.upper + 5.0
    open_loop = systems.simulate(system, Replay(), disturbed, 150, cost.dt, lower=lower, upper=upper)
    tracker = trajopt.PlanTracker(system, plan.states, plan.controls, cost.dt)
    closed_loop = systems.simulate(system, tracker, disturbed, 150, cost.dt, lower=lower, upper=upper)
    error_open = np.linalg.norm(open_loop.states[-1, :2] - plan.states[-1, :2])
    error_closed = np.linalg.norm(closed_loop.states[-1, :2] - plan.states[-1, :2])
    assert error_open > 1.0 and error_closed < 0.1


# --- (d) HEDAC on a grid with obstacles, equations (4.82) to (4.95) ----------------------------------

def two_rooms():
    """A 3 m x 2 m box with a wall in the middle. A door of 0.4 m joins the two rooms."""
    ws = maps.empty_room((0.0, 0.0), (3.0, 2.0), resolution=0.05)
    wall = np.zeros(ws.grid.shape, dtype=bool)
    wall[:, 29:31] = True
    wall[16:24, 29:31] = False
    return maps.Workspace(ws.grid, ~wall, wall, ws.distance, name="two_rooms")


def test_laplacian_has_no_flux_through_walls():
    """(4.90), (4.93): zero-Neumann walls. A constant field has zero Laplacian, and the matrix is symmetric."""
    ws = two_rooms()
    L = hedac.neumann_laplacian(ws.free, ws.grid.resolution)
    assert abs(L @ np.ones(L.shape[0])).max() < 1e-9
    assert abs(L - L.T).max() < 1e-9


def test_potential_solves_the_heat_equation_and_keeps_the_heat():
    """(4.87): k Laplace(psi) - psi + mu = 0. With closed walls, the sum of psi equals the sum of mu."""
    ws = two_rooms()
    target = maps.density_on_grid(ws, lambda p: np.exp(-np.sum((p - np.array([0.6, 1.0])) ** 2, axis=-1) / 0.05))
    field = hedac.Hedac(ws, target, diffusion=0.2, agent_sigma=0.1)
    psi = field.solve()
    mu = field.source_term()
    mu = mu / mu[ws.free].max()
    L = hedac.neumann_laplacian(ws.free, ws.grid.resolution)
    residual = 0.2 * (L @ psi[ws.free]) - psi[ws.free] + mu[ws.free]
    assert abs(residual).max() < 1e-9
    assert np.isclose(psi[ws.free].sum(), mu[ws.free].sum())
    assert psi[ws.free].min() >= -1e-12                               # the potential is not negative


def test_heat_goes_through_the_door_not_through_the_wall():
    """Page 74: obstacles are holes with the same wall condition, so the gradient leads around them."""
    ws = two_rooms()
    target = maps.density_on_grid(ws, lambda p: np.exp(-np.sum((p - np.array([0.6, 1.0])) ** 2, axis=-1) / 0.02))
    field = hedac.Hedac(ws, target, diffusion=0.5, agent_sigma=0.1)
    psi = field.solve()
    behind_wall = psi[ws.grid.cell((1.6, 0.3))]       # right room, far from the door
    at_door = psi[ws.grid.cell((1.6, 1.0))]           # right room, just behind the door
    assert at_door > 1.5 * behind_wall
    direction = field.direction((1.6, 0.3))
    assert direction[1] > 0.5                          # up along the wall, toward the door: not through the wall


def test_hedac_moves_up_the_potential():
    """Sign check of (4.86): +grad psi lowers the metric. The printed -grad psi drives away from the target."""
    ws, basis, _, density, _, c = mixture_problem()
    system = systems.SingleIntegrator()
    finals = {}
    for sign in (1.0, -1.0):
        field = hedac.Hedac(ws, density, diffusion=0.3, agent_sigma=0.15)
        rollout = systems.simulate(system, hedac.HedacController(field, system, 0.2, sign=sign), np.zeros(2), 600, 0.2,
                                   workspace=ws)
        finals[sign] = basis.trajectory_metric(rollout.positions, c, normalized=True)
    assert finals[1.0] < 0.1
    assert finals[-1.0] > 20.0 * finals[1.0]


def test_hedac_goes_around_obstacles_and_smc_does_not():
    """Page 77: HEDAC supports internal obstacles. SMC knows a rectangle only (page 72)."""
    ws = maps.lime_room()
    lower, upper = ws.free_bounds()
    basis = metric.FourierBasis(lower, upper, 10)
    mix = maps.random_mixture(np.random.default_rng(0), lower, upper)
    density = maps.density_on_grid(ws, mix.pdf, uniform_share=0.05)
    c = basis.coefficients_from_values(ws.grid.centers().reshape(-1, 2), density.ravel(), ws.grid.cell_area)
    system = systems.LimeDiffDrive()
    x0 = system.initial_state((0.0, 0.0), 0.0)
    field = hedac.Hedac(ws, density, diffusion=0.3, agent_sigma=0.15)
    with_map = systems.simulate(system, hedac.HedacController(field, system, 0.2), x0, 600, 0.2, workspace=ws)
    blind = systems.simulate(system, smc.SmcController(basis, c, system, 0.2), x0, 600, 0.2, workspace=ws,
                             lower=lower, upper=upper)
    rows, cols = ws.grid.cells(with_map.positions)
    assert ws.free[rows, cols].all()                                  # the guard of `simulate` holds
    assert with_map.blocked_steps < 0.15 * 600
    assert blind.blocked_steps > 2 * with_map.blocked_steps
    assert basis.trajectory_metric(with_map.positions, c, True) < basis.trajectory_metric(blind.positions, c, True)


# --- (e) baselines and the search application ---------------------------------------------------------

def test_lawnmower_sweeps_the_whole_room():
    ws = maps.empty_room()
    system = systems.SingleIntegrator()
    lanes = baselines.lanes_for_budget(ws, system.v_max * 180.0)
    waypoints = baselines.lawnmower_waypoints(ws, lanes, start=(0.0, 0.0))
    rollout = systems.simulate(system, baselines.WaypointController(system, ws, waypoints), np.zeros(2), 900, 0.2,
                               workspace=ws)
    spacing = baselines.free_extent(ws)[1] / (lanes - 1)
    flat = np.full(ws.grid.shape, 1.0 / 30.0)
    from fundamentals.ergodic_control.experiments import covered_mass_curve  # noqa: PLC0415

    covered = covered_mass_curve(ws, flat, rollout.positions, 0.6 * spacing)[-1]
    assert covered > 0.9


def test_navigator_drives_around_the_divider():
    """The divider of the Lime room is at x = 1.2 m, y from 1.3 m to 2.5 m."""
    ws = maps.lime_room()
    system = systems.LimeDiffDrive()
    start, goal = np.array([0.6, 1.9]), np.array([1.8, 1.9])
    assert not ws.segment_free(start, goal)
    controller = baselines.WaypointController(system, ws, [goal])
    rollout = systems.simulate(system, controller, system.initial_state(start, 0.0), 300, 0.2, workspace=ws)
    rows, cols = ws.grid.cells(rollout.positions)
    assert ws.free[rows, cols].all()
    reached = np.linalg.norm(rollout.positions - goal, axis=1).min()
    assert reached < 0.15 and rollout.path_length > 1.5 * np.linalg.norm(goal - start)


def test_greedy_stops_at_the_peak():
    ws, _, _, density, _, _ = mixture_problem()
    system = systems.SingleIntegrator()
    rollout = systems.simulate(system, baselines.GreedyController(system, ws, lambda: density, 0.2), np.zeros(2),
                               300, 0.2, workspace=ws)
    peak = ws.grid.centers()[np.unravel_index(np.argmax(density), density.shape)]
    assert np.linalg.norm(rollout.positions[-1] - peak) < 0.1


def test_sensor_does_not_see_through_the_divider():
    ws = maps.lime_room()
    belief, _ = search.random_belief(np.random.default_rng(0), ws)
    tracker = search.SearchTracker(ws, belief, search.Sensor(radius=0.5), dt=0.2)
    rows, cols = tracker.visible((0.9, 1.9))                   # 0.3 m left of the divider
    centers = ws.grid.centers()[rows, cols]
    assert len(rows) > 50 and centers[:, 0].max() < 1.2        # no visible cell behind the divider
    assert np.linalg.norm(centers - np.array([0.9, 1.9]), axis=1).max() <= 0.5


def test_belief_update_follows_bayes_rule():
    ws = maps.lime_room()
    belief, _ = search.random_belief(np.random.default_rng(1), ws)
    assert np.isclose(belief.sum(), 1.0) and belief[ws.occupied].sum() == 0.0
    tracker = search.SearchTracker(ws, belief, search.Sensor(radius=0.4, rate=0.5), dt=0.2)
    for _ in range(10):
        tracker.observe((0.0, 0.0))                             # 2 s in view
    cell = ws.grid.cell((0.1, 0.1))
    far = ws.grid.cell((3.0, -1.5))
    posterior = tracker.posterior()
    assert np.isclose(tracker.miss()[cell], np.exp(-0.5 * 2.0))
    assert np.isclose(posterior.sum(), 1.0)
    assert posterior[cell] < belief[cell] and posterior[far] > belief[far]
    assert np.all(np.diff(tracker.history) >= -1e-12) and 0.0 < tracker.history[-1] < 1.0


def test_ergodic_search_finds_the_object_sooner_than_the_lawnmower():
    """The claim of README section 9 on two seeds: HEDAC with the belief as target beats the lawnmower sweep."""
    ws = maps.lime_room()
    saved = []
    for seed in (0, 1):
        belief, _ = search.random_belief(np.random.default_rng(seed), ws)
        times = {}
        for method in ("hedac_exp", "lawnmower"):
            result = search.run_search(method, ws, belief, search.Sensor(0.4), (0.0, 0.0), 160.0, 0.2,
                                       np.random.default_rng(seed))
            times[method] = result["expected_time"]
            assert 0.0 <= result["p_detect_end"] <= 1.0
        saved.append(times["lawnmower"] - times["hedac_exp"])
    assert min(saved) > 10.0, saved


def test_one_experiment_run_gives_json_numbers():
    from fundamentals.ergodic_control import experiments  # noqa: PLC0415

    cfg = {**experiments.QUICK, "seconds": 20.0}
    out = experiments.coverage_task({"kind": "E1", "room": "empty", "seed": 0, "system": "single_integrator",
                                     "method": "smc", "cfg": cfg})
    json.dumps(out)
    assert out["metric"] > 0.0 and 0.0 <= out["mass"] <= 1.0 and len(out["metric_curve"]) == 4


def test_result_files_hold_statistics_and_the_drawn_paths(tmp_path):
    """README section 11: the JSON file holds no single run; the .npz file holds the seed-0 paths to 1 mm."""
    from fundamentals.ergodic_control import experiments  # noqa: PLC0415

    cfg = {**experiments.QUICK, "seconds": 20.0}
    runs = [experiments.coverage_task({"kind": "E1", "room": "empty", "seed": seed, "system": "single_integrator",
                                       "method": "smc", "cfg": cfg}) for seed in (0, 1)]
    records, arrays = experiments.path_records(experiments.drawn_runs(runs, cfg))
    assert [record["name"] for record in records] == ["E1__single_integrator__smc"]      # only seed 0 has a path
    out = tmp_path / "results.json"
    experiments.write_results(out, {"summary": experiments.summarize(runs, cfg), "paths": records}, arrays)
    payload, paths = experiments.read_results(out)
    assert experiments.paths_file(out).name == "results.paths.npz" and "runs" not in payload
    assert np.abs(paths[0]["xy"] - np.asarray(runs[0]["path"])).max() <= 0.5e-3 + 1e-9
    row = payload["summary"]["E1"][0]
    assert row["n"] == 2 and row["metric"]["n"] == 2 and len(row["metric_by_seed"]) == 2
    assert len(row["metric_curve_mean"]) == len(payload["summary"]["times"]["coverage"]) == 4


# --- the upstream notebooks -----------------------------------------------------------------------------

def test_verify_upstream_runs_a_notebook_and_reports_the_first_error(tmp_path):
    """The runner of the six upstream notebooks: a passing and a failing notebook, written here."""
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    from fundamentals.ergodic_control import verify_upstream  # noqa: PLC0415

    assert len(verify_upstream.NOTEBOOKS) == 6
    good = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 1 + 1\nprint(x)")])
    bad = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("y = 1"), nbformat.v4.new_code_cell("1 / 0")])
    nbformat.write(good, str(tmp_path / "good.ipynb"))
    nbformat.write(bad, str(tmp_path / "bad.ipynb"))
    passed = verify_upstream.run_notebook(tmp_path / "good.ipynb", tmp_path / "out" / "good", timeout=120)
    failed = verify_upstream.run_notebook(tmp_path / "bad.ipynb", tmp_path / "out" / "bad", timeout=120)
    assert passed["status"] == "pass" and passed["code_cells_executed"] == 1
    assert failed["status"] == "fail" and failed["first_error"]["cell"] == 1
    assert failed["first_error"]["ename"] == "ZeroDivisionError"
    assert (tmp_path / "out" / "good.executed.ipynb").exists()
