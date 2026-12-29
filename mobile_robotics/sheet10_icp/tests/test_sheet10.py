"""Tests of sheet 10 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise.

Seeded random data. Where a test uses random sets, the comment gives its false-failure probability.
"""

import ast
import math

import numpy as np
import pytest

from mobile_robotics import course

helpers = course.sibling(course.ROOT / "sheet10_icp", "helpers")


def random_rotation(rng, d):
    """A random proper rotation (det +1) in d dimensions."""
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def is_permutation_of(A, B):
    """True if the columns of A are the columns of B in some order."""
    key = lambda M: M[:, np.lexsort(M[::-1])]  # noqa: E731
    return A.shape == B.shape and np.array_equal(key(A), key(B))


# ------------------------------------------------------------------------- helpers (no task, always run)


def test_helpers_se2_compose_and_inverse():
    a, b = np.array([1.0, -2.0, 0.7]), np.array([0.3, 0.4, -2.0])
    np.testing.assert_allclose(helpers.compose(a, helpers.inverse(a)), 0.0, atol=1e-12)
    T = lambda p: np.array([[math.cos(p[2]), -math.sin(p[2]), p[0]], [math.sin(p[2]), math.cos(p[2]), p[1]], [0, 0, 1]])  # noqa: E731
    np.testing.assert_allclose(T(helpers.compose(a, b)), T(a) @ T(b), atol=1e-12)
    assert helpers.pose_error(helpers.compose(a, [0.3, 0.4, math.radians(5)]), a) == pytest.approx((0.5, 5.0))


def test_helpers_lidar_points_lie_on_the_walls():
    world = helpers.make_world()
    rng = np.random.default_rng(3)
    pose = helpers.sample_free_pose(world, rng)
    scan = helpers.raycast(world, pose, noise=0.0)
    assert 200 < len(scan) <= 271
    d = helpers.point_segment_distance(helpers.apply_pose(pose, scan), world.segments)
    assert d.max() < 1e-9


def test_helpers_sheet_sets_follow_the_sheet():
    s = helpers.sheet_sets(seed=5)
    assert s["X"].shape == (2, 16)
    for plain, shuffled in (("P1", "P3"), ("P2", "P4")):
        np.testing.assert_array_equal(s[shuffled], s[plain][:, s["perm_" + shuffled]])
        R, t = s["R_" + plain], s["t_" + plain]
        residual = R @ s[plain] + t[:, None] - s["X"]
        # Noise std 0.05 in each coordinate: a coordinate beyond 0.3 = 6 sigma has probability below 1e-7.
        assert np.abs(residual).max() < 0.3


# ------------------------------------------------------------------------------------- Ex 2: matching


def test_ex2_matching_is_a_permutation(mod):
    rng = np.random.default_rng(0)
    X, P = rng.normal(size=(2, 12)), rng.normal(size=(2, 12))
    assert is_permutation_of(mod.closest_point_matching(X, P), P)


def test_ex2_matching_undoes_a_shuffle(mod):
    rng = np.random.default_rng(1)
    X = helpers.l_shape()
    perm = rng.permutation(X.shape[1])
    P = X[:, perm] + 0.01 * rng.normal(size=X.shape)
    np.testing.assert_allclose(mod.closest_point_matching(X, P), X, atol=0.05)


def test_ex2_matching_takes_the_closest_pair_first(mod):
    # x1 and p0 are the closest pair (0.4), so x0 must take p1, although p0 is the nearest point of x0 too.
    X = np.array([[0.0, 1.0], [0.0, 0.0]])
    P = np.array([[0.6, 5.0], [0.0, 0.0]])
    np.testing.assert_array_equal(mod.closest_point_matching(X, P), np.array([[5.0, 0.6], [0.0, 0.0]]))


def test_ex2_matching_rejects_sets_of_other_size(mod):
    with pytest.raises(ValueError):
        mod.closest_point_matching(np.zeros((2, 4)), np.zeros((2, 5)))


def test_ex2_known_correspondences_need_one_step(mod):
    s = helpers.sheet_sets(seed=0)
    for name in ("P1", "P2"):
        result = mod.icp(s["X"], s[name], do_matching=False, iterations=1)
        assert result.rmse[-1] < 0.1


@pytest.mark.parametrize("which", ["P3", "P4"])
def test_ex2_icp_with_matching_aligns_the_shuffled_sets(mod, which):
    # Our run: 300 of 300 seeds converge for P3 (10 deg) and P4 (110 deg). 3 x the noise floor is the limit.
    for seed in range(20):
        s = helpers.sheet_sets(seed=seed)
        result = mod.icp(s["X"], s[which])
        assert helpers.true_partner_rmse(s, which, result) < 0.2, f"seed {seed}"


# ---------------------------------------------------------------------------------- Ex 3: SVD and R = I


@pytest.mark.parametrize("d", [2, 3])
def test_ex3_equal_centred_sets_give_the_identity(mod, d):
    rng = np.random.default_rng(d)
    for _ in range(50):
        X = rng.normal(size=(d, 8))
        shift = rng.normal(size=d)
        for guard in (True, False):
            R, t = mod.rigid_transform_svd(X, X + shift[:, None], guard=guard)
            np.testing.assert_allclose(R, np.eye(d), atol=1e-10)
            np.testing.assert_allclose(t, -shift, atol=1e-10)


@pytest.mark.parametrize("d", [2, 3])
def test_ex3_recovers_a_known_rigid_motion(mod, d):
    rng = np.random.default_rng(10 + d)
    for _ in range(20):
        P = rng.normal(size=(d, 10))
        R0, t0 = random_rotation(rng, d), rng.normal(size=d)
        R, t = mod.rigid_transform_svd(R0 @ P + t0[:, None], P)
        np.testing.assert_allclose(R, R0, atol=1e-10)
        np.testing.assert_allclose(t, t0, atol=1e-10)


def test_ex3_symmetric_psd_matrix_has_u_equal_v():
    """The key step of the proof: for W = sum p' p'^T (full rank) the SVD and the eigen-decomposition agree."""
    rng = np.random.default_rng(4)
    for d in (2, 3):
        for _ in range(50):
            Pc = rng.normal(size=(d, 9))
            Pc -= Pc.mean(axis=1, keepdims=True)
            U, s, Vt = np.linalg.svd(Pc @ Pc.T)
            np.testing.assert_allclose(U @ Vt, np.eye(d), atol=1e-10)
            np.testing.assert_allclose(s, np.sort(np.linalg.eigvalsh(Pc @ Pc.T))[::-1], rtol=1e-10)


def test_ex3_trace_inequality_behind_the_proof():
    """tr(Q W) <= tr(W) for every rotation Q if W is symmetric positive semi-definite (README, Ex 3)."""
    rng = np.random.default_rng(5)
    for d in (2, 3):
        Pc = rng.normal(size=(d, 7))
        W = Pc @ Pc.T
        for _ in range(500):
            assert np.trace(random_rotation(rng, d) @ W) <= np.trace(W) + 1e-12


def test_ex3_rank_deficient_w_has_an_svd_with_a_reflection():
    """W = diag(1, 0) has the SVD U = I, V = diag(1, -1). Then U V^T is a reflection, not I (README, Ex 3)."""
    W = np.diag([1.0, 0.0])
    U, S, V = np.eye(2), np.diag([1.0, 0.0]), np.diag([1.0, -1.0])
    np.testing.assert_array_equal(U @ S @ V.T, W)
    assert np.linalg.det(U @ V.T) == -1.0
    D = np.diag([1.0, np.linalg.det(U @ V.T)])           # the guard
    np.testing.assert_array_equal(U @ D @ V.T, np.eye(2))


def test_ex3_guard_gives_identity_for_equal_collinear_sets(mod):
    rng = np.random.default_rng(6)
    for _ in range(30):
        direction = rng.normal(size=2)
        X = np.outer(direction, rng.normal(size=8)) + rng.normal(size=(2, 1))
        R, _ = mod.rigid_transform_svd(X, X.copy(), guard=True)
        np.testing.assert_allclose(R, np.eye(2), atol=1e-9)


def test_ex3_collinear_3d_sets_have_many_optimal_rotations():
    """In 3D a line through the centroid stays fixed under each rotation about it: R = I is not unique."""
    rng = np.random.default_rng(7)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    Pc = np.outer(axis, rng.normal(size=6))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    for angle in (0.5, 1.5, 3.0):
        R = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K      # Rodrigues
        np.testing.assert_allclose(R @ Pc, Pc, atol=1e-12)


def test_ex3_minimal_error_formula_of_the_deck(mod):
    """Deck 18-icp p10: N_p E_min = sum(|x'|^2 + |p'|^2) - 2 (s1 + s2 + s3). The deck prints y' for p' and drops 1/N_p."""
    rng = np.random.default_rng(8)
    P = rng.normal(size=(3, 12))
    X = random_rotation(rng, 3) @ P + 0.1 * rng.normal(size=P.shape)
    R, t = mod.rigid_transform_svd(X, P)
    E = np.mean(np.sum((X - R @ P - t[:, None]) ** 2, axis=0))
    Xc, Pc = X - X.mean(axis=1, keepdims=True), P - P.mean(axis=1, keepdims=True)
    s = np.linalg.svd(Xc @ Pc.T, compute_uv=False)
    assert np.linalg.det(R) > 0
    assert E * P.shape[1] == pytest.approx(np.sum(Xc ** 2) + np.sum(Pc ** 2) - 2 * s.sum(), rel=1e-10)


# ------------------------------------------------------------------------------ the reflection case


def test_reflection_mirrored_set_without_guard_gives_det_minus_one(mod):
    rng = np.random.default_rng(9)
    P = rng.normal(size=(2, 10))
    X = np.diag([1.0, -1.0]) @ P                       # a mirror image: the best orthogonal fit is a reflection
    R_plain, _ = mod.rigid_transform_svd(X, P, guard=False)
    R_guard, _ = mod.rigid_transform_svd(X, P, guard=True)
    assert np.linalg.det(R_plain) == pytest.approx(-1.0)
    assert np.linalg.det(R_guard) == pytest.approx(1.0)


def test_reflection_nearly_collinear_sets(mod):
    """Points near one line, noise in both sets: R = U V^T without the guard is often a reflection.

    Each seed gives a reflection with probability near 1/2. No reflection in 100 seeds: probability near 2^-100.
    """
    reflections, worst = 0, 0.0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        line = np.stack([np.linspace(-3, 3, 12), np.zeros(12)])
        P = line + 0.02 * rng.normal(size=line.shape)
        angle = rng.uniform(-np.pi, np.pi)
        X = helpers.rot2(angle) @ (line + 0.02 * rng.normal(size=line.shape))
        R_plain, _ = mod.rigid_transform_svd(X, P, guard=False)
        R_guard, _ = mod.rigid_transform_svd(X, P, guard=True)
        reflections += np.linalg.det(R_plain) < 0
        assert np.linalg.det(R_guard) == pytest.approx(1.0)
        worst = max(worst, abs(math.degrees(helpers.wrap(math.atan2(R_guard[1, 0], R_guard[0, 0]) - angle))))
    assert reflections > 0
    assert worst < 3.0


def test_reflection_transposed_third_output_is_not_the_deck_formula():
    """A valid SVD with a rotation as V^T: U V^T (deck p10) and U (V^T)^T differ. See README, Course pitfall."""
    U, S, Vt = helpers.rot2(0.4), np.diag([3.0, 1.0]), helpers.rot2(-1.1)
    W = U @ S @ Vt
    R_deck = U @ Vt
    np.testing.assert_allclose(R_deck.T @ W, (R_deck.T @ W).T, atol=1e-12)   # the polar factor: R^T W is symmetric
    assert not np.allclose(U @ Vt.T, R_deck, atol=1e-3)


# --------------------------------------------------------------------------------- extension: parts


def test_ext_reject_pairs(mod):
    d = np.array([0.1, 2.0, 0.3, 0.05, 1.0])
    np.testing.assert_array_equal(mod.reject_pairs(d, "none"), np.ones(5, bool))
    np.testing.assert_array_equal(mod.reject_pairs(d, "distance", max_distance=0.5), d <= 0.5)
    np.testing.assert_array_equal(mod.reject_pairs(d, "trimmed", keep_fraction=0.6), [True, False, True, True, False])
    with pytest.raises(ValueError):
        mod.reject_pairs(d, "median")


def test_ext_select_points_all_and_uniform(mod):
    normals = np.tile([0.0, 1.0], (100, 1))
    np.testing.assert_array_equal(mod.select_points(normals, 100, "all"), np.arange(100))
    idx = mod.select_points(normals, 10, "uniform")
    assert len(idx) == 10 and idx[0] == 0 and idx[-1] == 99 and np.all(np.diff(idx) > 0)
    with pytest.raises(ValueError):
        mod.select_points(normals, 10, "random_walk")


def test_ext_normal_space_sampling_balances_directions(mod):
    normals = np.array([[0.0, 1.0]] * 90 + [[1.0, 0.0]] * 10)
    idx = mod.select_points(normals, 20, "normal_space", rng=np.random.default_rng(0))
    assert len(np.unique(idx)) == 20
    assert np.sum(normals[idx, 0] > 0.5) == 10            # all 10 rare normals; uniform sampling takes about 2
    assert np.sum(normals[mod.select_points(normals, 20, "uniform"), 0] > 0.5) <= 3


def test_ext_point_to_line_step_converges_on_exact_pairs(mod):
    dst = np.concatenate([np.stack([np.linspace(0, 4, 10), np.zeros(10)], 1),        # wall y = 0
                          np.stack([np.zeros(8), np.linspace(0.5, 3, 8)], 1),         # wall x = 0
                          np.stack([np.linspace(1, 3, 6), 4 - np.linspace(1, 3, 6)], 1)])   # slanted wall
    normals = np.concatenate([np.tile([0.0, 1.0], (10, 1)), np.tile([1.0, 0.0], (8, 1)),
                              np.tile([1.0, 1.0], (6, 1)) / math.sqrt(2)])
    truth = np.array([0.15, -0.1, math.radians(4.0)])
    src = helpers.apply_pose(helpers.inverse(truth), dst)
    pose = np.zeros(3)
    for _ in range(8):
        step, H = mod.point_to_line_step(helpers.apply_pose(pose, src), dst, normals)
        pose = helpers.compose(step, pose)
    np.testing.assert_allclose(pose, truth, atol=1e-9)
    assert H.shape == (3, 3) and np.allclose(H, H.T)


# ---------------------------------------------------------------------------------- extension: scan_match


def test_ext_scan_match_identity(mod):
    world = helpers.make_world()
    scan = helpers.raycast(world, helpers.sample_free_pose(world, np.random.default_rng(2)), noise=0.0)
    result = mod.scan_match(scan, scan.copy())
    np.testing.assert_allclose(result.pose, 0.0, atol=1e-6)
    assert result.converged and result.rmse < 1e-6


@pytest.mark.parametrize("seed", range(5))
def test_ext_scan_match_recovers_the_motion(mod, seed):
    pair = helpers.scan_pair(helpers.make_world(), seed, max_step=1.0, max_turn_deg=30.0)
    start = helpers.compose(pair["truth"], [0.2, -0.15, math.radians(6.0)])
    result = mod.scan_match(pair["reference"], pair["current"], start)
    dt, dr = helpers.pose_error(result.pose, pair["truth"])
    assert dt < 0.03 and dr < 0.5, (dt, dr)
    assert result.converged and 0.5 < result.inlier_fraction <= 1.0
    assert result.pose.shape == (3,) and result.hessian.shape == (3, 3)
    assert np.all(np.linalg.eigvalsh(result.hessian) > 0)


def test_ext_scan_match_options(mod):
    pair = helpers.scan_pair(helpers.make_world(), 7, max_step=1.0, max_turn_deg=30.0)
    start = helpers.compose(pair["truth"], [0.1, 0.1, math.radians(3.0)])
    for options in ({"metric": "point_to_point"}, {"sampling": "uniform", "n_samples": 80},
                    {"sampling": "normal_space", "n_samples": 80}, {"rejection": "distance"}):
        result = mod.scan_match(pair["reference"], pair["current"], start, **options)
        dt, dr = helpers.pose_error(result.pose, pair["truth"])
        assert dt < 0.05 and dr < 1.0, (options, dt, dr)


def test_ext_scan_match_checks_its_input(mod):
    good = np.random.default_rng(0).normal(size=(20, 2))
    with pytest.raises(ValueError):
        mod.scan_match(good.T, good)
    with pytest.raises(ValueError):
        mod.scan_match(good, good[:2])
    with pytest.raises(ValueError):
        mod.scan_match(good, good, metric="point_to_plane")


# ------------------------------------------------------------------------------- private course copy


@pytest.mark.private
def test_our_generator_has_the_size_noise_and_angles_of_the_framework():
    """Read the framework's generator as text (no execution) and compare its facts with our defaults."""
    source = (course.framework_dir("icp_framework") / "code" / "misc_tools.py").read_text()
    tree = ast.parse(source)
    lists = []
    for node in ast.walk(tree):
        if isinstance(node, ast.List) and node.elts and all(isinstance(e, ast.List) for e in node.elts):
            try:
                lists.append(ast.literal_eval(node))
            except ValueError:                             # a matrix of calls such as cos(theta)
                continue
    reference = np.array(lists[0], float)
    numbers = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, float)}
    assert reference.shape == helpers.l_shape().shape == (2, 16)
    assert {0.05, 10.0, 110.0} <= numbers


@pytest.mark.private
def test_official_solution_files_exist():
    d = course.official_solution_dir(10)
    assert (d / "sheet10sol.pdf").is_file() and (d / "ex10.zip").is_file()
