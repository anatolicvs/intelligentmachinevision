"""Tests of lecture 16, graph-based SLAM (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise.

Fixtures use only helpers.py, so a task that you did not fill in shows as OPEN, not as an error.
Tests with "data" in the name need a downloaded pose graph (helpers.DATA_DIR). They skip without it.
Random numbers come from fixed seeds. Where a test checks a statistic, the comment gives the chance that a
correct solution fails it for a new random seed.
"""

import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import least_squares

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
CHI2_3_95 = 7.814727903251178                  # 95 % quantile of chi-square with 3 degrees of freedom
DELTA = math.sqrt(CHI2_3_95)


def random_edges(rng, m):
    """m random edges: poses in a 10 m box with any heading, measurements up to 3 m and any angle."""
    xi = rng.uniform([-5, -5, -np.pi], [5, 5, np.pi], (m, 3))
    xj = rng.uniform([-5, -5, -np.pi], [5, 5, np.pi], (m, 3))
    z = rng.uniform([-3, -3, -np.pi], [3, 3, np.pi], (m, 3))
    return xi, xj, z


def homogeneous(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]], [0.0, 0.0, 1.0]])


@pytest.fixture(scope="module")
def small_graph():
    """A simulated Manhattan graph: 120 poses, odometry and loop closures, with ground truth."""
    return helpers.simulate_manhattan(120, seed=3, grid=6, p_loop=0.5, min_gap=10)


def need(name):
    if not helpers.have_dataset(name):
        pytest.skip(f"data set {name!r} missing: {helpers.dataset_path(name)} (run.py --fetch downloads it)")
    return helpers.load_dataset(name)


# ---------------------------------------------------------------------------------------------------------------
# helpers.py (no task): reused PoRA code and the simulator
# ---------------------------------------------------------------------------------------------------------------

def test_helpers_se2_matches_pora_slam_utils():
    rng = np.random.default_rng(0)
    xi, xj, _ = random_edges(rng, 50)
    su = helpers.slam_utils
    for a, b in zip(xi, xj):
        np.testing.assert_allclose(helpers.se2_between(a, b), su.se2_between(a, b), atol=1e-12)
        np.testing.assert_allclose(helpers.se2_compose(a, b), su.se2_compose(a, b), atol=1e-12)


def test_helpers_g2o_round_trip(tmp_path, small_graph):
    path = tmp_path / "g.g2o"
    helpers.write_g2o(small_graph, path)
    g = helpers.read_g2o(path)
    assert (g.n_poses, g.n_edges) == (small_graph.n_poses, small_graph.n_edges)
    np.testing.assert_allclose(g.z, small_graph.z, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(g.info, small_graph.info, rtol=1e-8)
    np.testing.assert_allclose(g.poses, small_graph.poses, rtol=1e-8, atol=1e-9)


def test_helpers_simulator_has_loops_and_truth(small_graph):
    g = small_graph
    assert g.truth.shape == (g.n_poses, 3)
    assert np.sum(g.kind == helpers.ODOMETRY) == g.n_poses - 1
    assert np.sum(g.kind == helpers.LOOP) > 20
    np.testing.assert_allclose(g.poses[0], g.truth[0])
    assert helpers.ate_rmse(g.truth, g.truth) < 1e-12


def test_helpers_ate_ignores_a_rigid_motion():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(50, 3))
    moved = helpers.se2_compose(np.array([3.0, -2.0, 0.7]), truth)
    assert helpers.ate_rmse(moved, truth) < 1e-9


# ---------------------------------------------------------------------------------------------------------------
# Task 1: the error of one edge and its Jacobians
# ---------------------------------------------------------------------------------------------------------------

def test_task1_wrap_angle(mod):
    a = np.linspace(-50.0, 50.0, 1001)
    w = np.asarray(mod.wrap_angle(a))
    assert w.shape == a.shape
    assert np.all(w >= -np.pi) and np.all(w <= np.pi)
    k = (a - w) / (2 * np.pi)
    np.testing.assert_allclose(k, np.round(k), atol=1e-9)        # only whole turns removed
    assert float(mod.wrap_angle(1.5 * np.pi)) == pytest.approx(-0.5 * np.pi)
    assert float(mod.wrap_angle(0.3)) == pytest.approx(0.3)


def test_task1_error_is_zero_for_an_exact_measurement(mod):
    rng = np.random.default_rng(2)
    xi, xj, _ = random_edges(rng, 100)
    e = mod.edge_error(xi, xj, helpers.se2_between(xi, xj))
    np.testing.assert_allclose(e, 0.0, atol=1e-12)


def test_task1_error_equals_the_pora_residual(mod):
    """PoRA ch14 uses se2_rel_residual(se2_between(xi, xj), z) as the pose-graph residual (slam_utils.py:49)."""
    rng = np.random.default_rng(3)
    xi, xj, z = random_edges(rng, 100)
    su = helpers.slam_utils
    ref = np.array([su.se2_rel_residual(su.se2_between(a, b), c) for a, b, c in zip(xi, xj, z)])
    e = np.asarray(mod.edge_error(xi, xj, z))
    np.testing.assert_allclose(e[:, :2], ref[:, :2], atol=1e-12)
    np.testing.assert_allclose(np.sin(e[:, 2] - ref[:, 2]), 0.0, atol=1e-12)


def test_task1_error_equals_the_matrix_form(mod):
    """e = t2v(Z^-1 Xi^-1 Xj) with 3 x 3 homogeneous matrices (Grisetti et al. 2010, eq. 30)."""
    rng = np.random.default_rng(4)
    xi, xj, z = random_edges(rng, 30)
    for a, b, c in zip(xi, xj, z):
        E = np.linalg.inv(homogeneous(c)) @ np.linalg.inv(homogeneous(a)) @ homogeneous(b)
        e = np.asarray(mod.edge_error(a, b, c))
        assert e.shape == (3,)
        np.testing.assert_allclose(e[:2], E[:2, 2], atol=1e-12)
        np.testing.assert_allclose([math.cos(e[2]), math.sin(e[2])], [E[0, 0], E[1, 0]], atol=1e-12)
        assert -np.pi <= e[2] <= np.pi


def test_task1_angle_error_wraps(mod):
    xi = np.array([0.0, 0.0, np.pi - 0.1])
    xj = np.array([1.0, 0.0, -np.pi + 0.1])
    e = mod.edge_error(xi, xj, np.array([0.0, 0.0, 0.0]))
    assert e[2] == pytest.approx(0.2)                     # not 0.2 - 2 pi


def test_task1_jacobians_match_finite_differences(mod):
    rng = np.random.default_rng(5)
    xi, xj, z = random_edges(rng, 200)
    A, B = mod.edge_jacobians(xi, xj, z)
    assert np.shape(A) == np.shape(B) == (200, 3, 3)
    eps = 1e-6
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        for which, jac in ((0, A), (1, B)):
            plus = mod.edge_error(xi + d, xj, z) if which == 0 else mod.edge_error(xi, xj + d, z)
            minus = mod.edge_error(xi - d, xj, z) if which == 0 else mod.edge_error(xi, xj - d, z)
            diff = np.asarray(plus) - np.asarray(minus)
            diff[:, 2] = (diff[:, 2] + np.pi) % (2 * np.pi) - np.pi
            np.testing.assert_allclose(np.asarray(jac)[:, :, k], diff / (2 * eps), atol=1e-6)


def test_task1_one_edge_shapes(mod):
    A, B = mod.edge_jacobians(np.zeros(3), np.ones(3), np.zeros(3))
    assert np.shape(A) == np.shape(B) == (3, 3)
    assert np.shape(mod.edge_error(np.zeros(3), np.ones(3), np.zeros(3))) == (3,)


# ---------------------------------------------------------------------------------------------------------------
# Task 2: the sparse system, the gauge, one Gauss-Newton step
# ---------------------------------------------------------------------------------------------------------------

def tiny_graph():
    """6 poses, 9 edges, one edge stored backwards and one pair measured twice."""
    rng = np.random.default_rng(6)
    poses = rng.uniform([-3, -3, -np.pi], [3, 3, np.pi], (6, 3))
    i = np.array([0, 1, 2, 3, 4, 5, 0, 4, 1])
    j = np.array([1, 2, 3, 4, 5, 0, 3, 1, 2])
    z = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi], (9, 3))
    L = rng.normal(size=(9, 3, 3))
    info = np.einsum("mab,mcb->mac", L, L) + 0.5 * np.eye(3)        # random symmetric positive definite
    return helpers.PoseGraph(poses, i, j, z, info)


def stacked_error(mod, g, x):
    return np.asarray(mod.edge_error(x[g.i], x[g.j], g.z)).ravel()


def test_task2_edge_chi2(mod):
    g = tiny_graph()
    e = np.asarray(mod.edge_error(g.poses[g.i], g.poses[g.j], g.z))
    expected = np.array([ek @ om @ ek for ek, om in zip(e, g.info)])
    np.testing.assert_allclose(mod.edge_chi2(g.poses, g), expected, rtol=1e-12)


def test_task2_H_and_b_equal_J_T_Omega_J_and_J_T_Omega_e(mod):
    """Reference: J of the stacked errors by central differences, H = J^T W J, b = J^T W e (W block diagonal)."""
    g = tiny_graph()
    x = g.poses
    weights = np.linspace(0.2, 1.0, g.n_edges)
    e0 = stacked_error(mod, g, x)
    J = np.zeros((3 * g.n_edges, 3 * g.n_poses))
    eps = 1e-6
    for c in range(3 * g.n_poses):
        d = np.zeros(3 * g.n_poses)
        d[c] = eps
        diff = stacked_error(mod, g, x + d.reshape(-1, 3)) - stacked_error(mod, g, x - d.reshape(-1, 3))
        diff[2::3] = (diff[2::3] + np.pi) % (2 * np.pi) - np.pi
        J[:, c] = diff / (2 * eps)
    for w in (None, weights):
        W = sp.block_diag([om * (1.0 if w is None else w[k]) for k, om in enumerate(g.info)]).toarray()
        H, b = mod.build_system(x, g, w)
        assert sp.issparse(H) and H.shape == (3 * g.n_poses, 3 * g.n_poses)
        np.testing.assert_allclose(H.toarray(), J.T @ W @ J, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(b, J.T @ W @ e0, rtol=1e-6, atol=1e-6)


def test_task2_H_is_symmetric_and_singular_without_the_anchor(mod, small_graph):
    """A rigid motion of all poses changes no error: H has exactly 3 zero eigenvalues (the gauge)."""
    g = small_graph
    H, _ = mod.build_system(g.poses, g)
    D = H.toarray()
    np.testing.assert_allclose(D, D.T, atol=1e-9 * np.abs(D).max())
    ev = np.linalg.eigvalsh(D)
    assert np.all(ev[:3] < 1e-9 * ev[-1]) and ev[3] > 1e-6 * ev[-1]


def test_task2_the_anchor_does_not_move(mod, small_graph):
    g = small_graph
    H, b = mod.build_system(g.poses, g)
    for anchor in (0, 7):
        dx = mod.solve_step(H, b, anchor=anchor)
        assert np.shape(dx) == (g.n_poses, 3)
        assert np.all(np.asarray(dx)[anchor] == 0.0)


def test_task2_one_step_solves_the_linear_translation_case(mod, small_graph):
    """Exact measurements, exact angles, wrong positions: the error is linear in the positions, so one step is exact."""
    g = small_graph
    z = helpers.se2_between(g.truth[g.i], g.truth[g.j])
    start = g.truth.copy()
    start[1:, :2] += np.random.default_rng(7).normal(scale=0.5, size=(g.n_poses - 1, 2))
    lin = helpers.PoseGraph(start, g.i, g.j, z, g.info, truth=g.truth, kind=g.kind)
    x1 = np.asarray(mod.gauss_newton_step(start, lin))
    np.testing.assert_allclose(x1[:, :2], g.truth[:, :2], atol=1e-8)
    np.testing.assert_allclose(np.sin(x1[:, 2] - g.truth[:, 2]), 0.0, atol=1e-8)     # -pi and +pi: same heading
    np.testing.assert_allclose(np.cos(x1[:, 2] - g.truth[:, 2]), 1.0, atol=1e-8)
    assert float(np.sum(mod.edge_chi2(x1, lin))) < 1e-12


def test_task2_chi2_falls_after_one_step(mod, small_graph):
    g = small_graph
    before = float(np.sum(mod.edge_chi2(g.poses, g)))
    after = float(np.sum(mod.edge_chi2(mod.gauss_newton_step(g.poses, g), g)))
    assert after < 0.1 * before


def test_task2_apply_step_wraps_and_does_not_change_its_input(mod):
    x = np.array([[0.0, 0.0, 3.0], [1.0, 1.0, -3.0]])
    keep = x.copy()
    out = mod.apply_step(x, np.array([[1.0, 2.0, 0.5], [0.0, 0.0, -0.5]]))
    np.testing.assert_array_equal(x, keep)
    np.testing.assert_allclose(out[:, :2], [[1.0, 2.0], [1.0, 1.0]])
    np.testing.assert_allclose(out[:, 2], [3.5 - 2 * np.pi, -3.5 + 2 * np.pi])


# ---------------------------------------------------------------------------------------------------------------
# Task 3: the loop
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_task3_gn_converges_to_a_consistent_chi2_and_a_small_trajectory_error(mod, seed):
    g = helpers.simulate_manhattan(300, seed=seed)
    x, log = mod.optimize(g, method="gn")
    assert log["converged"] and log["stop"] == "rel_tol" and log["iterations"] <= 15
    assert len(log["chi2"]) == log["iterations"] + 1
    # At the optimum chi2 follows about a chi-square law with dof = 3 m - 3 (n - 1) degrees of freedom.
    # Bound: 6 standard deviations, sqrt(2 dof). A correct solver fails it for a new seed with p < 1e-6.
    dof = 3 * g.n_edges - 3 * (g.n_poses - 1)
    assert abs(log["chi2"][-1] - dof) < 6 * math.sqrt(2 * dof)
    assert helpers.ate_rmse(x, g.truth) < 0.2 * helpers.ate_rmse(g.poses, g.truth)


def test_task3_lm_cost_never_rises_and_gn_agrees(mod, small_graph):
    g = small_graph
    xg, gn = mod.optimize(g, method="gn", rel_tol=1e-10)
    xl, lm = mod.optimize(g, method="lm", rel_tol=1e-10, max_iters=300)
    assert lm["converged"]
    assert np.all(np.diff(lm["cost"]) <= 0.0)
    assert lm["chi2"][-1] == pytest.approx(gn["chi2"][-1], rel=1e-6)
    assert helpers.ate_rmse(xl, xg) < 1e-4


def test_task3_stop_rule_and_log(mod, small_graph):
    g = small_graph
    x, log = mod.optimize(g, method="gn", max_iters=1)
    assert log["iterations"] == 1 and not log["converged"] and log["stop"] == "max_iters"
    assert {"cost", "chi2", "iterations", "seconds", "converged", "stop"} <= set(log)
    assert log["seconds"] >= 0.0
    np.testing.assert_allclose(log["cost"], log["chi2"])          # l2: the cost is the plain chi2


def test_task3_the_end_point_is_stationary(mod, small_graph):
    g = small_graph
    x, _ = mod.optimize(g, method="gn", rel_tol=1e-12)
    H, b = mod.build_system(x, g)
    _, b0 = mod.build_system(g.poses, g)
    assert np.abs(b[3:]).max() < 1e-7 * np.abs(b0[3:]).max()


def test_task3_matches_scipy_least_squares(mod):
    """An independent minimizer (MINPACK through scipy, numerical Jacobian) on a small graph reaches our chi2."""
    g = helpers.simulate_manhattan(40, seed=11, grid=4, min_gap=8, p_loop=0.6)
    L = np.linalg.cholesky(g.info)                                 # Omega = L L^T, chi2 = |L^T e|^2

    def residuals(v):
        x = np.vstack([g.poses[:1], v.reshape(-1, 3)])
        e = helpers.se2_between(g.z, helpers.se2_between(x[g.i], x[g.j]))
        return np.einsum("mba,mb->ma", L, e).ravel()

    res = least_squares(residuals, g.poses[1:].ravel(), method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    x, log = mod.optimize(g, method="gn", rel_tol=1e-12)
    assert log["chi2"][-1] == pytest.approx(2.0 * res.cost, rel=1e-8)
    other = res.x.reshape(-1, 3)
    np.testing.assert_allclose(x[1:, :2], other[:, :2], atol=1e-6)
    np.testing.assert_allclose(np.sin(x[1:, 2] - other[:, 2]), 0.0, atol=1e-6)     # scipy does not wrap angles


# ---------------------------------------------------------------------------------------------------------------
# Task 4: robust kernels
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kernel", ["l2", "huber", "cauchy", "gm"])
def test_task4_weight_is_the_derivative_of_the_cost(mod, kernel):
    s = np.array([0.01, 0.5, 2.0, 5.0, 9.0, 30.0, 400.0])           # no point at the Huber kink delta^2
    eps = 1e-6
    fd = (mod.robust_cost(s + eps, kernel, DELTA) - mod.robust_cost(s - eps, kernel, DELTA)) / (2 * eps)
    np.testing.assert_allclose(mod.robust_weight(s, kernel, DELTA), fd, rtol=1e-6)


def test_task4_kernel_values(mod):
    s = np.array([0.0, 1.0, 4.0, 100.0])
    np.testing.assert_allclose(mod.robust_weight(s, "l2", 2.0), 1.0)
    np.testing.assert_allclose(mod.robust_cost(s, "l2", 2.0), s)
    np.testing.assert_allclose(mod.robust_weight(s, "huber", 2.0), [1.0, 1.0, 1.0, 0.2])
    np.testing.assert_allclose(mod.robust_cost(s, "huber", 2.0), [0.0, 1.0, 4.0, 36.0])
    np.testing.assert_allclose(mod.robust_weight(s, "cauchy", 2.0), [1.0, 0.8, 0.5, 1.0 / 26.0])
    np.testing.assert_allclose(mod.robust_cost(s, "cauchy", 2.0), 4.0 * np.log1p(s / 4.0))
    np.testing.assert_allclose(mod.robust_weight(s, "gm", 2.0), [1.0, 0.64, 0.25, 1.0 / 676.0])
    np.testing.assert_allclose(mod.robust_cost(s, "gm", 2.0), [0.0, 0.8, 2.0, 400.0 / 104.0])
    big = np.array([1e2, 1e4, 1e6])
    for kernel in ("huber", "cauchy", "gm"):
        assert np.all(mod.robust_cost(big, kernel, 2.0) < big), kernel
    # The pull of a far outlier fades: the faster, the more redescending the kernel.
    w = [mod.robust_weight(np.array([1e4]), k, 2.0)[0] for k in ("huber", "cauchy", "gm")]
    assert w[0] > w[1] > w[2]
    with pytest.raises(ValueError):
        mod.robust_weight(s, "tukey-typo", 1.0)


def test_task4_pull_of_a_far_edge(mod):
    """README, Task 4: |d rho(|r|^2) / dr| = 2 w sqrt(s) for a whitened error r. Far away: Huber 2 delta,
    Cauchy about 2 delta^2 / sqrt(s), Geman-McClure about 2 delta^4 / s^1.5."""
    r = np.array([30.0, -40.0, 120.0])                     # s = 16900, far beyond delta^2 = 7.8
    s = float(r @ r)
    eps = 1e-3
    for kernel, far in (("huber", 2 * DELTA), ("cauchy", 2 * DELTA ** 2 / math.sqrt(s)), ("gm", 2 * DELTA ** 4 / s ** 1.5)):
        grad = []
        for unit in np.eye(3):
            up, down = r + eps * unit, r - eps * unit
            grad.append((mod.robust_cost(np.array([up @ up]), kernel, DELTA)[0]
                         - mod.robust_cost(np.array([down @ down]), kernel, DELTA)[0]) / (2 * eps))
        pull = float(np.linalg.norm(grad))
        assert pull == pytest.approx(2 * mod.robust_weight(np.array([s]), kernel, DELTA)[0] * math.sqrt(s), rel=1e-5)
        assert pull == pytest.approx(far, rel=2e-3), kernel


@pytest.mark.parametrize("seed", [0, 1])
def test_task4_cauchy_keeps_the_map_with_false_loop_closures(mod, seed):
    """10 % false loop closures. L2 breaks the map; Cauchy keeps the clean error and switches the false loops off."""
    clean = helpers.simulate_manhattan(300, seed=seed)
    n_false = int(round(0.1 * np.sum(clean.kind == helpers.LOOP)))
    g = helpers.add_false_loops(clean, n_false, seed=seed + 100)
    x_clean, _ = mod.optimize(clean)
    x_l2, _ = mod.optimize(g)
    x_cauchy, _ = mod.optimize(g, kernel="cauchy", delta=DELTA)
    ate_clean, ate_l2, ate_cauchy = (helpers.ate_rmse(x, g.truth) for x in (x_clean, x_l2, x_cauchy))
    # Fixed seeds. run.py (500 poses, 20 seeds, 10 % false): L2 ATE 3.56 to 4.73 m; Cauchy median 0.066 m against
    # 0.065 m without false loops; Cauchy gave every false loop closure a weight below 0.1 in all 20 runs.
    assert ate_l2 > 1.0
    assert ate_cauchy < ate_clean + 0.05
    w = mod.robust_weight(mod.edge_chi2(x_cauchy, g), "cauchy", DELTA)
    assert np.mean(w[g.kind == helpers.FALSE_LOOP] < 0.1) > 0.9
    assert np.mean(w[g.kind == helpers.LOOP] > 0.5) > 0.9


# ---------------------------------------------------------------------------------------------------------------
# Task 5: sparsity
# ---------------------------------------------------------------------------------------------------------------

def test_task5_nnz_prediction(mod, small_graph):
    g = small_graph
    x = g.poses + np.random.default_rng(8).normal(scale=0.01, size=g.poses.shape)   # no exact zeros in H
    H, _ = mod.build_system(x, g)
    assert mod.hessian_nnz(g.n_poses, g.i, g.j) == H.nnz
    t = tiny_graph()                                   # one pair twice, one edge backwards
    pairs = {(min(a, b), max(a, b)) for a, b in zip(t.i, t.j)}
    assert mod.hessian_nnz(t.n_poses, t.i, t.j) == 9 * (6 + 2 * len(pairs))
    assert mod.build_system(t.poses, t)[0].nnz == 9 * (6 + 2 * len(pairs))


def test_task5_dense_and_sparse_steps_agree(mod, small_graph):
    g = small_graph
    H, b = mod.build_system(g.poses, g)
    np.testing.assert_allclose(mod.solve_dense(H, b), mod.solve_step(H, b), atol=1e-9)


def test_task5_reordering_cuts_the_fill_of_the_factor(mod):
    g = helpers.simulate_manhattan(400, seed=0)
    H, _ = mod.build_system(g.poses, g)
    natural = mod.factor_nnz(H, ordering="NATURAL")
    colamd = mod.factor_nnz(H, ordering="COLAMD")
    assert 0 < colamd < natural / 2


def test_task5_the_fill_of_H_falls_with_the_graph_size(mod):
    fills = []
    for n in (100, 200, 400):
        g = helpers.simulate_manhattan(n, seed=0)
        fills.append(mod.hessian_nnz(g.n_poses, g.i, g.j) / (3 * n) ** 2)
    assert fills[0] > fills[1] > fills[2]


# ---------------------------------------------------------------------------------------------------------------
# Public data sets (skip without the download) and the private course copy
# ---------------------------------------------------------------------------------------------------------------

def test_data_files_match_their_checksums():
    present = [name for name in helpers.DATASETS if helpers.have_dataset(name)]
    if not present:
        pytest.skip(f"no data set in {helpers.DATA_DIR}")
    for name in present:
        assert helpers.sha256_of(helpers.dataset_path(name)) == helpers.DATASETS[name].sha256, name


def test_data_intel_gn_reaches_its_minimum(mod):
    g = need("intel")
    x, log = mod.optimize(g, method="gn")
    assert log["chi2"][0] == pytest.approx(5.1497e6, rel=1e-4)
    assert log["converged"] and log["iterations"] <= 10
    assert log["chi2"][-1] == pytest.approx(215.830, rel=1e-4)
    assert max(log["chi2"]) > log["chi2"][0]        # the first GN step goes uphill, the next ones fix it


def test_data_m3500_gn_and_lm_agree(mod):
    g = need("m3500")
    _, gn = mod.optimize(g, method="gn")
    _, lm = mod.optimize(g, method="lm")
    assert gn["converged"] and lm["converged"]
    assert gn["chi2"][-1] == pytest.approx(137.913, rel=1e-4)
    assert lm["chi2"][-1] == pytest.approx(gn["chi2"][-1], rel=1e-5)


@pytest.mark.private
def test_private_deck_16_is_in_the_course_copy():
    """The lesson cites deck pages; the deck has 36 pages (text/pages/16-graph-slam.pages.txt)."""
    assert course.slides_pdf("16-graph-slam").is_file()
    text = (course.COURSE / "text" / "pages" / "16-graph-slam.pages.txt").read_text(encoding="utf-8")
    assert "===== page 36 =====" in text and "===== page 37 =====" not in text
