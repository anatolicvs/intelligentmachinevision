"""Tests of lecture 15, grid-based SLAM with Rao-Blackwellized particle filters (ours).

They run against solution.py, or against exercise.py with MR_TARGET=exercise. Fixtures use only helpers.py and the
reused sheets (06, 08, 09, 10), so a task that you did not fill in shows as OPEN, not as an error.
Each task test compares with a computation of its own in this file (brute force, a loop, NumPy, Monte Carlo).
Random numbers come from fixed seeds. Where a test checks a statistic, the comment gives the chance that a correct
solution fails it for a new seed.
"""

import itertools
import math

import numpy as np
import pytest
from scipy.special import logsumexp

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
mapping = helpers.mapping
ANGLES, MAX_RANGE, MATCH_RANGE = helpers.ANGLES, helpers.MAX_RANGE, helpers.MATCH_RANGE
ZERO_NOISE = (0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def room():
    """The 6 m x 5 m room of sheet 08 in a larger grid, mapped from 60 known poses (sheet 08 integrate_scan)."""
    segs = mapping.helpers.room_segments()
    geo = helpers.GridGeometry.from_bounds(-4.05, 10.05, -4.05, 9.05, helpers.RESOLUTION)
    rng = np.random.default_rng(0)
    poses = mapping.helpers.loop_poses(60)
    logodds = mapping.helpers.empty_logodds(geo)
    for p in poses:
        r = mapping.helpers.simulate_scan(p, segs, ANGLES, MAX_RANGE, helpers.RANGE_NOISE, rng)
        logodds = mapping.integrate_scan(logodds, geo, p, r, ANGLES, MAX_RANGE)
    return {"segments": segs, "geometry": geo, "map": logodds, "poses": poses}


def scan_at(room, pose, seed=1):
    rng = np.random.default_rng(seed)
    return mapping.helpers.simulate_scan(pose, room["segments"], ANGLES, MAX_RANGE, helpers.RANGE_NOISE, rng)


def brute_distance(occupied, resolution, cap):
    """Distance of each cell center to the closest occupied cell center, by trying all of them."""
    cells = np.argwhere(occupied)
    if len(cells) == 0:
        return np.full(occupied.shape, float(cap))
    rows, cols = np.indices(occupied.shape)
    best = np.full(occupied.shape, np.inf)
    for r, c in cells:
        best = np.minimum(best, np.hypot(rows - r, cols - c))
    return np.minimum(best * resolution, cap)


def bilinear(dist, row_f, col_f):
    """Bilinear interpolation between cell centers, indices clamped at the border."""
    r0, c0 = np.floor(row_f).astype(int), np.floor(col_f).astype(int)
    fr, fc = row_f - r0, col_f - c0
    n_r, n_c = dist.shape

    def at(r, c):
        return dist[np.clip(r, 0, n_r - 1), np.clip(c, 0, n_c - 1)]

    return ((1 - fr) * (1 - fc) * at(r0, c0) + (1 - fr) * fc * at(r0, c0 + 1)
            + fr * (1 - fc) * at(r0 + 1, c0) + fr * fc * at(r0 + 1, c0 + 1))


def own_log_likelihood(dist, geo, poses, ranges, angles=ANGLES, max_range=MAX_RANGE, sigma=helpers.SIGMA_HIT,
                       z_hit=helpers.Z_HIT, z_rand=helpers.Z_RAND, cap=helpers.D_CAP):
    """Our second implementation of the beam endpoint model, written without scipy.ndimage."""
    poses = np.atleast_2d(poses)
    out = np.zeros(len(poses))
    for k, (r, a) in enumerate(zip(ranges, angles)):
        if not (np.isfinite(r) and 0.0 < r < max_range):
            continue
        ex = poses[:, 0] + r * np.cos(poses[:, 2] + a)
        ey = poses[:, 1] + r * np.sin(poses[:, 2] + a)
        col_f = (ex - geo.origin[0]) / geo.resolution - 0.5
        row_f = (ey - geo.origin[1]) / geo.resolution - 0.5
        off = (row_f < -0.5) | (row_f > geo.shape[0] - 0.5) | (col_f < -0.5) | (col_f > geo.shape[1] - 0.5)
        d = np.where(off, cap, bilinear(dist, row_f, col_f))
        out += np.log(z_hit * np.exp(-0.5 * (d / sigma) ** 2) / (math.sqrt(2 * math.pi) * sigma) + z_rand / max_range)
    return out


def odometry_target(prev, u):
    return helpers.mcl_motion.apply_odometry(np.atleast_2d(prev), u)


# ---------------------------------------------------------------------------------------------------- helpers.py
def test_helpers_rounded_path_has_equal_steps_and_follows_the_waypoints():
    w = helpers.loop_world()
    p = helpers.rounded_path(w.waypoints, helpers.STEP, w.corner_radius)
    step = np.hypot(*np.diff(p[:, :2], axis=0).T)
    assert np.all(np.abs(step - helpers.STEP) < 0.01)          # chords of the 1 m arcs are 0.4 % shorter
    np.testing.assert_allclose(p[0], [2.0, 2.0, 0.0], atol=1e-9)
    assert np.hypot(*(p[-1, :2] - w.waypoints[-1])) < helpers.STEP


def test_helpers_simulated_odometry_noise_has_the_model_spread():
    """Odometry minus the true motion, over the standard deviation of deck 06 p13: a sample std near 1.

    621 values: the standard error of the sample std is about 1 / sqrt(2 * 621) = 0.028. The tolerance 0.15 is
    5.3 of those: false failure below 1e-6.
    """
    run = helpers.simulate_run(helpers.loop_world(), seed=3)
    u_true = helpers.mcl_motion.odometry_from_poses(run.truth[:-1], run.truth[1:])
    std = np.array([helpers.mcl_motion.noise_std(u, helpers.ALPHA) for u in u_true])
    z = (run.odometry - u_true) / std
    z[:, [0, 2]] = helpers.wrap((run.odometry - u_true)[:, [0, 2]]) / std[:, [0, 2]]
    assert abs(z.std() - 1.0) < 0.15
    assert run.ranges.shape == (run.steps + 1, helpers.N_BEAMS)


def test_helpers_log_pose_density_matches_the_mcl_lesson():
    rng = np.random.default_rng(2)
    prev = np.array([1.0, 2.0, 0.4])
    u = np.array([0.1, 0.3, -0.05])
    x = odometry_target(prev, u) + rng.normal(scale=[0.02, 0.02, 0.01], size=(40, 3))
    want = helpers.mcl_motion.pose_density(x, u, prev, helpers.ALPHA)
    np.testing.assert_allclose(np.exp(helpers.log_pose_density(x, u, prev, helpers.ALPHA)), want, rtol=1e-10)


def test_helpers_local_window_cells_are_the_same_cells():
    geo = helpers.loop_world().geometry
    rows, cols, sub = helpers.local_window(geo, (0.3, 17.2))         # near a corner: the window is cut
    assert sub.shape == (rows.stop - rows.start, cols.stop - cols.start)
    cells = np.array([[0, 0], [sub.shape[0] - 1, sub.shape[1] - 1], [3, 7]])
    np.testing.assert_allclose(sub.cell_centers(cells), geo.cell_centers(cells + [rows.start, cols.start]))


def test_helpers_trajectory_follows_the_parents():
    history = [np.array([[0.0, 0, 0], [0, 0, 0]]), np.array([[1.0, 0, 0], [2, 0, 0]]), np.array([[3.0, 0, 0], [4, 0, 0]])]
    parents = [np.array([1, 1]), np.array([0, 1])]          # step 1: both copy particle 1; step 2: no change
    np.testing.assert_allclose(helpers.trajectory(history, parents, 0)[:, 0], [0, 2, 3])
    np.testing.assert_allclose(helpers.trajectory(history, parents, 1)[:, 0], [0, 2, 4])
    assert list(helpers.ancestors_at(parents, 1)) == [1]
    assert list(helpers.ancestors_at(parents, 2)) == [0, 1]


def test_derivation_rao_blackwellization_by_enumeration():
    """Deck p6 and p8, checked on a world small enough to list every map and every path (no task needed).

    5 cells, each free or occupied (32 maps, prior 0.3 each). The robot starts in cell 0 and gets "one cell forward"
    twice: it moves 1 cell (p 0.8), 0 cells (p 0.1) or 2 cells (p 0.1), at most to cell 3. Each reading reports the
    cell in front of the robot, right with p 0.85. We check:
    (1) joint = path posterior x map posterior given the path, and the map term needs no odometry (deck p6);
    (2) given the path, the cells are independent: occupancy grid mapping is exact here (deck p6, sheet 08);
    (3) the path posterior grows by the motion model times the likelihood of the reading in the particle's own map
        posterior (deck p8: "relative to its own map").
    """
    n_cells, prior = 5, 0.3
    maps = np.array(list(itertools.product([0, 1], repeat=n_cells)))
    p_map = np.prod(np.where(maps == 1, prior, 1 - prior), axis=1)

    def motion(a, b):
        return sum(p for step, p in ((0, 0.1), (1, 0.8), (2, 0.1)) if min(a + step, 3) == b)

    def sensor(z, x):                                           # p(z | x, m) for all maps at once
        return np.where(maps[:, x + 1] == z, 0.85, 0.15)

    z = (1, 0, 1)                                               # readings at t = 0, 1, 2
    paths = list(itertools.product(range(4), repeat=2))
    joint = np.array([p_map * motion(0, x1) * motion(x1, x2) * sensor(z[0], 0) * sensor(z[1], x1) * sensor(z[2], x2)
                      for x1, x2 in paths])
    joint /= joint.sum()
    path_post = joint.sum(axis=1)
    for a, (x1, x2) in enumerate(paths):
        if path_post[a] == 0.0:
            continue
        mp = p_map * sensor(z[0], 0) * sensor(z[1], x1) * sensor(z[2], x2)    # no motion term: u is not needed
        mp /= mp.sum()
        np.testing.assert_allclose(joint[a], path_post[a] * mp, atol=1e-15)                       # (1)
        cell = np.array([mp[maps[:, c] == 1].sum() for c in range(n_cells)])
        np.testing.assert_allclose(mp, np.prod(np.where(maps == 1, cell, 1 - cell), axis=1), atol=1e-12)   # (2)
    post1 = {}                                                  # t = 1: path posterior and the map of each path
    for x1 in range(4):
        w = p_map * motion(0, x1) * sensor(z[0], 0) * sensor(z[1], x1)
        post1[x1] = (w.sum(), w / w.sum() if w.sum() > 0 else w)
    total = sum(v[0] for v in post1.values())
    rec = np.array([post1[x1][0] / total * motion(x1, x2) * float(sensor(z[2], x2) @ post1[x1][1]) for x1, x2 in paths])
    np.testing.assert_allclose(rec / rec.sum(), path_post, atol=1e-12)                             # (3)


# ---------------------------------------------------------------------------------------------------- Task 1
def test_task1_distance_field_equals_brute_force(mod):
    rng = np.random.default_rng(4)
    logodds = rng.normal(size=(17, 23)) - 1.2                   # about 12 % occupied (l > 0)
    for cap in (0.35, 10.0):
        np.testing.assert_allclose(mod.distance_field(logodds, 0.1, cap=cap),
                                   brute_distance(logodds > 0, 0.1, cap), atol=1e-12)
    np.testing.assert_allclose(mod.distance_field(logodds, 0.05, threshold=1.0, cap=10.0),
                               brute_distance(logodds > 1.0, 0.05, 10.0), atol=1e-12)
    assert np.all(mod.distance_field(np.full((4, 5), -1.0), 0.1, cap=0.7) == 0.7)   # no occupied cell


def test_task1_likelihood_equals_our_second_implementation(mod, room):
    geo = room["geometry"]
    dist = brute_distance(room["map"] > 0, geo.resolution, helpers.D_CAP)
    truth = room["poses"][11]
    ranges = scan_at(room, truth)
    rng = np.random.default_rng(5)
    poses = truth + rng.normal(scale=[0.05, 0.05, 0.03], size=(25, 3))
    poses[0] = [-3.9, 8.8, 0.3]                                 # most end points off the grid
    np.testing.assert_allclose(mod.scan_log_likelihood(dist, geo, poses, ranges, ANGLES),
                               own_log_likelihood(dist, geo, poses, ranges), rtol=1e-10, atol=1e-8)


def test_task1_beams_without_a_hit_do_not_count(mod, room):
    geo = room["geometry"]
    dist = brute_distance(room["map"] > 0, geo.resolution, helpers.D_CAP)
    truth = room["poses"][20]
    ranges = scan_at(room, truth)
    cut = ranges.copy()
    cut[::3] = MAX_RANGE
    keep = np.ones(len(ranges), bool)
    keep[::3] = False
    a = mod.scan_log_likelihood(dist, geo, truth, cut, ANGLES)
    b = mod.scan_log_likelihood(dist, geo, truth, ranges[keep], ANGLES[keep])
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_task1_per_beam_term_equals_the_likelihood_field_of_the_mcl_lesson(mod):
    """fundamentals/mcl/sensor_models.py LikelihoodFieldModel.prob_from_distance: the same p(d), another lesson."""
    from fundamentals.mcl.sensor_models import LikelihoodFieldModel
    geo = helpers.GridGeometry((0.0, 0.0), 0.1, (20, 20))
    d_cells = np.linspace(0.0, 0.3, 20)
    dist = np.tile(d_cells, (20, 1))                           # the distance grows with the column
    lf = LikelihoodFieldModel(z_hit=helpers.Z_HIT, z_rand=helpers.Z_RAND, sigma_hit=helpers.SIGMA_HIT,
                              max_range=MAX_RANGE)
    for col in (0, 7, 13):                                     # one beam that ends on a cell center
        pose = np.array([0.05 + 0.1 * col - 1.0, 1.05, 0.0])
        got = mod.scan_log_likelihood(dist, geo, pose, np.array([1.0]), np.array([0.0]))
        np.testing.assert_allclose(got, np.log(lf.prob_from_distance(d_cells[col])), rtol=1e-12)


def test_task1_true_pose_beats_shifted_poses(mod, room):
    geo = room["geometry"]
    dist = mod.distance_field(room["map"], geo.resolution)
    for k in (3, 25, 44):
        truth = room["poses"][k]
        ranges = scan_at(room, truth, seed=k)
        shifts = np.array([[0.1, 0, 0], [-0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0], [0, 0, 0.05], [0, 0, -0.05]])
        ll = mod.scan_log_likelihood(dist, geo, np.vstack([truth, truth + shifts]), ranges, ANGLES)
        assert np.argmax(ll) == 0


# ---------------------------------------------------------------------------------------------------- Task 2
def make_particles(room, prev, maps, logw):
    return helpers.ParticleSet(np.array(prev, float), np.array(maps, float), np.array(logw, float), room["geometry"])


def test_task2_weigh_in_the_old_map_then_map_with_known_poses(mod, room):
    """Each particle uses its own map, before the scan enters it. Then the map equals sheet 08 integrate_scan."""
    geo, base = room["geometry"], room["map"]
    truth = room["poses"][7]
    ranges = scan_at(room, truth)
    u = np.array([0.0, 0.3, 0.0])
    targets = np.array([truth, truth + [0.15, 0.0, 0.0], truth + [0.0, 0.0, 0.08]])
    prev = targets - 0.3 * np.column_stack([np.cos(targets[:, 2]), np.sin(targets[:, 2]), np.zeros(3)])
    other = np.where(room["map"] > 0, -2.0, room["map"])          # a map without walls
    ps = make_particles(room, prev, [base, base, other], [0.0, -1.0, 2.0])
    old = ps.maps.copy()
    gain = mod.motion_proposal_step(ps, u, ranges, ANGLES, np.random.default_rng(0), alpha=ZERO_NOISE)
    np.testing.assert_allclose(ps.poses, targets, atol=1e-12)
    np.testing.assert_allclose(ps.logw, np.array([0.0, -1.0, 2.0]) + gain, atol=1e-12)
    for i in range(3):
        dist = brute_distance(old[i] > 0, geo.resolution, helpers.D_CAP)
        want = own_log_likelihood(dist, geo, targets[i], ranges, max_range=MATCH_RANGE)[0]
        assert gain[i] == pytest.approx(want, rel=1e-9)
        np.testing.assert_allclose(ps.maps[i], mapping.integrate_scan(old[i], geo, targets[i], ranges, ANGLES, MAX_RANGE),
                                   atol=1e-12)
    assert gain[0] > gain[1] and gain[0] > gain[2]


def test_task2_beams_near_the_end_of_the_range_do_not_weigh_but_map(mod, room):
    """Beams of MATCH_RANGE m or more give no weight (helpers.MATCH_RANGE: the frontier bias), but they map free cells."""
    geo = room["geometry"]
    prev = np.array([[3.0, 2.5, 0.0], [3.0, 2.6, 0.1]])
    ranges = np.full(len(ANGLES), 0.5 * (MATCH_RANGE + MAX_RANGE))        # all beams between 3.0 m and 3.5 m
    ps = make_particles(room, prev, np.repeat(room["map"][None], 2, axis=0), [0.0, 0.0])
    gain = mod.motion_proposal_step(ps, np.array([0.0, 0.3, 0.0]), ranges, ANGLES, np.random.default_rng(3),
                                    alpha=ZERO_NOISE)
    np.testing.assert_allclose(gain, 0.0)
    assert np.sum(ps.maps[0] != room["map"]) > 100                         # the scan still entered the map


def test_task2_samples_have_the_motion_model_spread(mod):
    """1000 particles, a scan without hits: the new poses spread like sheet 06 sample_motion_model.

    The sample std of 1000 draws has a relative standard error of 2.2 %. The tolerance of 12 % is 5.4 of those
    for each of the three numbers: false failure below 1e-6.
    """
    n = 1000
    prev = np.tile([2.0, 1.0, 0.2], (n, 1))
    u = np.array([0.2, 0.3, -0.1])
    ps = helpers.ParticleSet(prev.copy(), np.zeros((n, 1, 1)), np.zeros(n), helpers.GridGeometry((0.0, 0.0), 0.1, (1, 1)))
    gain = mod.motion_proposal_step(ps, u, np.full(len(ANGLES), MAX_RANGE), ANGLES, np.random.default_rng(6),
                                    alpha=helpers.ALPHA)
    hat = helpers.mcl_motion.odometry_from_poses(prev, ps.poses)
    np.testing.assert_allclose(hat.std(axis=0), helpers.mcl_motion.noise_std(u, helpers.ALPHA), rtol=0.12)
    np.testing.assert_allclose(gain, 0.0)                       # no hit, no information: equal weights


# ---------------------------------------------------------------------------------------------------- Task 3
def test_task3_finds_the_true_pose_from_a_perturbed_guess(mod, room):
    geo = room["geometry"]
    for k, offset in ((5, (0.15, -0.1, 0.05)), (30, (-0.2, 0.1, -0.08)), (48, (0.1, 0.15, 0.1))):
        truth = room["poses"][k]
        ranges = scan_at(room, truth, seed=k)
        pose, ok = mod.scan_match_pose(room["map"], geo, ranges, ANGLES, truth + np.array(offset))
        assert ok
        assert np.hypot(*(pose[:2] - truth[:2])) < 0.03 and abs(helpers.wrap(pose[2] - truth[2])) < 0.01
        dist = brute_distance(room["map"] > 0, geo.resolution, helpers.D_CAP)
        ll = own_log_likelihood(dist, geo, np.vstack([pose, truth + offset]), ranges)
        assert ll[0] > ll[1]


def test_task3_reports_failure_without_points(mod, room):
    geo = room["geometry"]
    truth = room["poses"][9]
    ranges = scan_at(room, truth)
    guess = truth + [0.05, 0.0, 0.0]
    pose, ok = mod.scan_match_pose(np.zeros(geo.shape), geo, ranges, ANGLES, guess)     # empty map
    assert not ok and np.allclose(pose, guess)
    few = np.full_like(ranges, MAX_RANGE)
    few[:helpers.MIN_POINTS - 1] = ranges[:helpers.MIN_POINTS - 1]
    pose, ok = mod.scan_match_pose(room["map"], geo, few, ANGLES, guess)                  # too few hits
    assert not ok and np.allclose(pose, guess)


def test_task3_never_returns_a_far_jump(mod, room):
    geo = room["geometry"]
    rng = np.random.default_rng(7)
    for k in range(10):
        truth = room["poses"][5 * k]
        ranges = scan_at(room, truth, seed=100 + k)
        guess = truth + rng.uniform([-0.8, -0.8, -0.6], [0.8, 0.8, 0.6])
        pose, ok = mod.scan_match_pose(room["map"], geo, ranges, ANGLES, guess)
        if ok:
            assert np.hypot(*(pose[:2] - guess[:2])) <= helpers.MAX_JUMP_XY + 1e-12
            assert abs(helpers.wrap(pose[2] - guess[2])) <= helpers.MAX_JUMP_THETA + 1e-12
        else:
            np.testing.assert_allclose(pose, guess)


# ---------------------------------------------------------------------------------------------------- Task 4
def test_task4_gaussian_equals_weighted_numpy_moments(mod):
    rng = np.random.default_rng(8)
    pts = rng.normal(size=(60, 3)) * [0.1, 0.05, 0.04] + [1.0, 2.0, 0.3]
    lt = 3.0 * rng.normal(size=60) - 800.0                      # exp(-800) is 0 in floating point
    mu, cov, log_eta = mod.gaussian_from_samples(pts, lt)
    w = np.exp(lt - lt.max())
    np.testing.assert_allclose(mu, np.average(pts, axis=0, weights=w), atol=1e-12)
    np.testing.assert_allclose(cov, np.cov(pts.T, aweights=w, bias=True), atol=1e-12)
    assert log_eta == pytest.approx(logsumexp(lt), rel=1e-12)


def test_task4_gaussian_keeps_a_cloud_around_pi_whole(mod):
    pts = np.array([[0.0, 0.0, np.pi - 0.01], [0.0, 0.0, -np.pi + 0.01], [0.0, 0.0, np.pi - 0.03]])
    mu, cov, _ = mod.gaussian_from_samples(pts, np.zeros(3))
    assert abs(helpers.wrap(mu[2] - (np.pi - 0.01))) < 1e-12
    assert cov[2, 2] == pytest.approx(np.var([0.0, 0.02, -0.02]), rel=1e-9)
    with pytest.raises(ValueError):
        mod.gaussian_from_samples(pts, np.full(3, -np.inf))


def test_task4_weight_approximates_the_marginal_likelihood(mod, room):
    """Deck p29: the weight eta dV approximates the integral of p(z | x, m) p(x | x_prev, u) dx.

    Our second estimate is Monte Carlo: the mean of p(z | x_s, m) over 40,000 draws x_s of the motion model.
    Its effective sample size here is about 3,000 (computed below): a standard error of about 0.02 in log.
    The tolerance 0.15 is about 7 of those: false failure below 1e-9.
    """
    geo = room["geometry"]
    prev, truth = room["poses"][13], room["poses"][14]
    u = helpers.mcl_motion.odometry_from_poses(prev, truth)
    ranges = scan_at(room, truth, seed=14)
    ps = make_particles(room, prev[None], room["map"][None], [0.0])
    ok = mod.improved_proposal_step(ps, u, ranges, ANGLES, np.random.default_rng(9), use_motion=True)
    assert ok[0]
    dist = brute_distance(room["map"] > 0, geo.resolution, helpers.D_CAP)
    draws = helpers.pf.sample_motion_model(np.random.default_rng(10), u, np.tile(prev, (40_000, 1)), helpers.ALPHA)
    ll = own_log_likelihood(dist, geo, draws, ranges, max_range=MATCH_RANGE)
    w = np.exp(ll - ll.max())
    assert w.sum() ** 2 / np.sum(w * w) > 1000                  # effective sample size of the Monte Carlo estimate
    assert ps.logw[0] == pytest.approx(logsumexp(ll) - math.log(len(ll)), abs=0.15)


def test_task4_improved_samples_are_closer_than_motion_samples(mod, room):
    """30 particles at the same pose with the true map. The improved proposal puts the new poses nearer the truth.

    Our solution, random seeds 0-19 of this step: RMS position error 0.0127 m (improved) against 0.0233 m (motion),
    heading 0.0091 rad against 0.0165 rad. The ratio improved / motion: mean 0.55, largest 0.70 (position and
    heading). The test asks for a ratio below 0.8 in both, about 3.5 standard deviations above the mean ratio.
    """
    prev, truth = room["poses"][21], room["poses"][22]
    u = helpers.mcl_motion.odometry_from_poses(prev, truth)
    ranges = scan_at(room, truth, seed=22)
    n = 30
    a = make_particles(room, np.tile(prev, (n, 1)), np.repeat(room["map"][None], n, axis=0), np.zeros(n))
    b = a.copy()
    mod.improved_proposal_step(a, u, ranges, ANGLES, np.random.default_rng(11))
    mod.motion_proposal_step(b, u, ranges, ANGLES, np.random.default_rng(11))

    def rms(p):
        return (np.sqrt(np.mean(np.sum((p[:, :2] - truth[:2]) ** 2, axis=1))),
                np.sqrt(np.mean(helpers.wrap(p[:, 2] - truth[2]) ** 2)))

    (ip, ih), (mp, mh) = rms(a.poses), rms(b.poses)
    assert ip < 0.8 * mp and ih < 0.8 * mh


def test_task4_failed_match_falls_back_to_the_motion_model(mod, room):
    geo = room["geometry"]
    prev, truth = room["poses"][2], room["poses"][3]
    u = helpers.mcl_motion.odometry_from_poses(prev, truth)
    ranges = scan_at(room, truth)
    ps = make_particles(room, prev[None], np.zeros((1, *geo.shape)), [0.5])
    ok = mod.improved_proposal_step(ps, u, ranges, ANGLES, np.random.default_rng(12), alpha=ZERO_NOISE)
    assert not ok[0]
    np.testing.assert_allclose(ps.poses[0], odometry_target(prev, u)[0], atol=1e-12)
    hits = int(np.sum(ranges < MATCH_RANGE))
    p_cap = helpers.Z_HIT * math.exp(-0.5 * (helpers.D_CAP / helpers.SIGMA_HIT) ** 2) / (
        math.sqrt(2 * math.pi) * helpers.SIGMA_HIT) + helpers.Z_RAND / MATCH_RANGE
    assert ps.logw[0] == pytest.approx(0.5 + hits * math.log(p_cap), rel=1e-9)


def test_task4_deck_form_ignores_the_odometry_and_the_paper_form_does_not(mod, room):
    """Course pitfall of Task 4. Particle B predicted a pose 8 cm beside the truth; the scan matcher pulls it back.

    Deck p26-28 (motion model = constant): A and B get the same weight (our solution: a difference of 1.5e-6).
    Paper eq. 15-17: B loses 17.7 nats in our solution, because the odometry says that B cannot be where its scan
    fits. The weights do not depend on the random draw of the new pose, so the numbers are fixed.
    """
    prev, truth = room["poses"][36], room["poses"][37]
    u = helpers.mcl_motion.odometry_from_poses(prev, truth)
    ranges = scan_at(room, truth, seed=37)
    side = np.array([-np.sin(prev[2]), np.cos(prev[2]), 0.0])
    gains = {}
    for use_motion in (False, True):
        ps = make_particles(room, np.vstack([prev, prev + 0.08 * side]), np.repeat(room["map"][None], 2, axis=0),
                            [0.0, 0.0])
        ok = mod.improved_proposal_step(ps, u, ranges, ANGLES, np.random.default_rng(13), use_motion=use_motion)
        assert ok.all()
        gains[use_motion] = ps.logw.copy()
    assert abs(gains[False][0] - gains[False][1]) < 0.5
    assert gains[True][1] < gains[True][0] - 10.0


# ---------------------------------------------------------------------------------------------------- Task 5
def test_task5_neff_formula_and_its_extremes(mod):
    rng = np.random.default_rng(14)
    for n in (1, 7, 40):
        assert mod.effective_sample_size(np.zeros(n)) == pytest.approx(n)
        logw = rng.normal(size=n) * 2.0 - 3000.0
        w = np.exp(logw - logw.max())
        w /= w.sum()
        assert mod.effective_sample_size(logw) == pytest.approx(1.0 / np.sum(w ** 2), rel=1e-12)
        assert mod.effective_sample_size(logw + 777.0) == pytest.approx(mod.effective_sample_size(logw), rel=1e-12)
    assert mod.effective_sample_size(np.array([0.0, -np.inf, -np.inf])) == pytest.approx(1.0)
    assert mod.effective_sample_size(np.array([0.0, -1e6])) == pytest.approx(1.0)


def test_task5_no_resampling_above_the_threshold(mod, room):
    ps = make_particles(room, np.zeros((4, 3)), np.zeros((4, 2, 2)), np.log([0.3, 0.3, 0.2, 0.2]))
    same, idx = mod.resample_if_needed(ps, np.random.default_rng(15), threshold=0.5)
    assert idx is None and same is ps


def test_task5_resampling_copies_the_maps_and_resets_the_weights(mod, room):
    n = 5
    maps = np.arange(n * 6, dtype=float).reshape(n, 2, 3)
    poses = np.column_stack([np.arange(n), np.zeros(n), np.zeros(n)]).astype(float)
    ps = make_particles(room, poses, maps, [-50.0, 0.0, -50.0, -50.0, -50.0])     # particle 1 has all the weight
    new, idx = mod.resample_if_needed(ps, np.random.default_rng(16), threshold=0.5)
    assert idx is not None and list(idx) == [1] * n
    np.testing.assert_allclose(new.poses, np.tile(poses[1], (n, 1)))
    np.testing.assert_allclose(new.maps, np.repeat(maps[1][None], n, axis=0))
    np.testing.assert_allclose(new.logw, 0.0)
    new.maps[0, 0, 0] = -99.0                                   # the copies must not share memory
    assert ps.maps[1, 0, 0] == 6.0 and new.maps[1, 0, 0] == 6.0


def test_task5_selective_resampling_keeps_more_hypotheses(mod):
    """Deck p32-33. 30 particles, each its own hypothesis; each step adds N(0, 0.25^2) to every log weight.

    The weights carry no information, so a good filter should keep all hypotheses. After 40 steps our solution keeps
    7.20 (std 1.16 over 100 trials) when it resamples at every step and 13.58 (std 2.22) with the n_eff rule.
    Over 20 trials the standard error of the difference of the means is about 0.56; the test asks for 3:
    false failure below 1e-6.
    """
    geo = helpers.GridGeometry((0.0, 0.0), 1.0, (1, 1))
    alive = {}
    for threshold in (math.inf, 0.5):
        ends = []
        for k in range(20):
            rng = np.random.default_rng(10_000 + k)
            ps = helpers.ParticleSet(np.column_stack([np.arange(30.0), np.zeros(30), np.zeros(30)]),
                                     np.zeros((30, 1, 1)), np.zeros(30), geo)
            for _ in range(40):
                ps.logw = ps.logw + 0.25 * rng.standard_normal(30)
                ps, _ = mod.resample_if_needed(ps, rng, threshold)
            ends.append(len(np.unique(ps.poses[:, 0])))
        alive[threshold] = np.mean(ends)
    assert alive[0.5] > alive[math.inf] + 3.0


def test_task5_threshold_inf_resamples_at_every_step(mod, room):
    ps = make_particles(room, np.zeros((6, 3)), np.zeros((6, 1, 1)), np.zeros(6))
    new, idx = mod.resample_if_needed(ps, np.random.default_rng(17), threshold=math.inf)
    assert idx is not None and sorted(idx) == list(range(6))   # equal weights: each particle once (sheet 09 SUS)
    assert new is not ps


# ---------------------------------------------------------------------------------------------------- the whole filter
def test_whole_filter_maps_the_room_better_than_odometry(mod):
    """The sheet 08 room as a short run: 42 steps around both boxes. Improved proposal, n_eff resampling, N = 3.

    Our solution, run seeds 0-9: ATE 0.017-0.093 m; odometry alone 0.135-0.831 m. Run seed 0: 0.018 m against
    0.462 m; map precision 1.00 against 0.49.
    """
    segs = mapping.helpers.room_segments()
    world = helpers.World("room", segs, np.array([(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.6)]),
                          helpers.GridGeometry.from_bounds(-1.05, 7.05, -1.05, 6.05, helpers.RESOLUTION),
                          corner_radius=0.5)
    run = helpers.simulate_run(world, seed=0)
    out = helpers.run_rbpf(mod, run, "improved_neff", 3, seed=0)
    odo = helpers.run_rbpf(mod, run, "odometry", 1, seed=0)
    assert out["ate"] < 0.05 and out["ate"] < 0.5 * odo["ate"]
    assert out["occupied_precision"] > odo["occupied_precision"]
