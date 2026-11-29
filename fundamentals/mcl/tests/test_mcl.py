"""Tests of the MCL lesson. Each test checks one statement of fundamentals/mcl/README.md.

Run from the repository root:
    pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests
NumPy, SciPy and pytest only. No test needs more than a few seconds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from scipy.spatial import cKDTree

from fundamentals.mcl import mcl, motion, resampling, sampling, sensor_models, world

RNG_SEED = 20230525  # the date of sheet 04


def rng(k: int = 0) -> np.random.Generator:
    return np.random.default_rng(RNG_SEED + k)


# --- stage 1: samplers (sheet 04 Ex 1, L06 p15, p20, p22, p42-43) -----------------------------------

@pytest.mark.parametrize("name", ["twelve_uniforms", "box_muller", "rejection"])
def test_each_normal_sampler_has_the_requested_mean_and_std(name):
    x = sampling.SAMPLERS[name](rng(1), 3.0, 2.0, 200_000)
    se = 2.0 / math.sqrt(x.size)
    assert abs(x.mean() - 3.0) < 4 * se
    assert abs(x.std() / 2.0 - 1.0) < 0.01


def test_the_sum_of_12_uniforms_never_leaves_six_sigma():
    x = sampling.sample_normal_twelve(rng(2), 0.0, 1.5, 500_000)
    assert np.abs(x).max() <= 6 * 1.5


def test_the_sum_of_12_uniforms_follows_the_exact_irwin_hall_cdf():
    x = sampling.sample_normal_twelve(rng(3), 0.0, 1.0, 200_000)
    assert stats.kstest(x, lambda v: sampling.irwin_hall_cdf(v + 6.0)).pvalue > 0.01


def test_the_sum_of_12_uniforms_has_excess_kurtosis_minus_0_1():
    x = sampling.sample_normal_twelve(rng(4), 0.0, 1.0, 1_000_000)
    assert abs(stats.kurtosis(x) - (-1.2 / 12)) < 0.02


def test_irwin_hall_and_normal_cdf_differ_by_at_most_0_0024():
    x = np.linspace(-6, 6, 120_001)
    d = np.abs(sampling.irwin_hall_cdf(x + 6) - stats.norm.cdf(x)).max()
    assert 0.0022 < d < 0.0024


def test_box_muller_passes_a_ks_test_against_the_standard_normal():
    x = sampling.sample_normal_boxmuller(rng(5), 0.0, 1.0, 50_000)
    assert stats.kstest(x, "norm").pvalue > 0.01


def test_rejection_sampling_accepts_one_proposal_in_four_for_a_5_sigma_box():
    target = sampling.rejection_acceptance_rate(5.0)
    _, tries = sampling.sample_distribution(rng(6), lambda a: sampling.prob_normal(a, 1.0), 5.0,
                                            sampling.prob_normal(0.0, 1.0), 100_000)
    assert abs(target - 0.2507) < 1e-4
    assert abs(100_000 / tries - target) < 0.005


def test_the_triangular_sampler_has_std_b_and_support_sqrt6_b():
    b = 0.7
    x = sampling.sample_triangular(rng(7), 0.0, b, 300_000)
    assert abs(x.std() / b - 1) < 0.01
    assert np.abs(x).max() <= math.sqrt(6) * b
    edges = np.linspace(-math.sqrt(6) * b, math.sqrt(6) * b, 41)
    hist, _ = np.histogram(x, edges, density=True)
    mid = 0.5 * (edges[1:] + edges[:-1])
    assert np.abs(hist - sampling.prob_triangular(mid, b)).max() < 0.03


@pytest.mark.parametrize("density", [sampling.prob_normal, sampling.prob_triangular])
def test_the_l06_p15_densities_integrate_to_one(density):
    a = np.linspace(-10, 10, 400_001)
    assert abs(np.trapezoid(density(a, 1.3), a) - 1.0) < 1e-6


# --- stage 2: odometry motion model (L06 p11-16, p24; sheet 04 Ex 2) ---------------------------------

def test_without_noise_the_motion_model_moves_exactly_by_the_odometry():
    # sheet 04 Ex 2c start pose and odometry, written as (rot1, trans, rot2)
    out = motion.sample_motion_model_odometry(rng(8), [[2.0, 4.0, 0.0]], [np.pi / 2, 1.0, 0.0], (0, 0, 0, 0))
    assert np.allclose(out, [[2.0, 5.0, np.pi / 2]])


def test_two_calls_with_the_same_input_give_different_poses():
    # sheet 04 Ex 2b: each evaluation draws new noise, so the result changes
    x, u = [[2.0, 4.0, 0.0]], [np.pi / 2, 1.0, 0.0]
    g = rng(9)
    a = motion.sample_motion_model_odometry(g, x, u, motion.ALPHA_SHEET04)
    b = motion.sample_motion_model_odometry(g, x, u, motion.ALPHA_SHEET04)
    assert not np.allclose(a, b)


def test_odometry_from_poses_inverts_apply_odometry():
    g = rng(10)
    poses = np.column_stack([g.uniform(-5, 5, (500, 2)), g.uniform(-np.pi, np.pi, 500)])
    u = np.column_stack([g.uniform(-2, 2, 500), g.uniform(0.01, 3, 500), g.uniform(-2, 2, 500)])
    back = motion.odometry_from_poses(poses, motion.apply_odometry(poses, u))
    assert np.allclose(motion.wrap_angle(back - u), 0.0, atol=1e-9)


def test_sampled_motion_parameters_have_the_l06_p13_standard_deviations():
    x0, u, alpha = np.zeros(3), np.array([0.3, 2.0, 0.2]), motion.ALPHA_SHEET06
    samples = motion.sample_motion_model_odometry(rng(11), np.tile(x0, (200_000, 1)), u, alpha)
    hat = motion.odometry_from_poses(np.tile(x0, (200_000, 1)), samples)
    assert np.allclose(hat.std(axis=0), motion.noise_std(u, alpha), rtol=0.01)
    assert np.allclose(hat.mean(axis=0), u, atol=0.003)


U_DENS, ALPHA_DENS = np.array([0.3, 2.0, 0.2]), motion.ALPHA_SHEET06
U_SLIP, ALPHA_SLIP = np.array([0.3, 1.0, 0.2]), (0.1, 0.1, 0.3, 0.05)  # a wheel that slips: large alpha3


def _pose_grid(step_xy=0.02, n_theta=80):
    x = np.arange(-0.4, 2.8, step_xy) + 0.5 * step_xy
    y = np.arange(-1.8, 2.8, step_xy) + 0.5 * step_xy
    th = np.linspace(-1.2, 2.2, n_theta)
    X, Y, TH = np.meshgrid(x, y, th, indexing="ij")
    return np.stack([X, Y, TH], -1).reshape(-1, 3), step_xy * step_xy * (th[1] - th[0])


def test_the_pose_density_integrates_to_one_and_the_slide_density_to_trans():
    pts, dv = _pose_grid()
    ours = motion.pose_density(pts, U_DENS, np.zeros(3), ALPHA_DENS).sum() * dv
    slide = motion.motion_model_odometry(pts, U_DENS, np.zeros(3), ALPHA_DENS).sum() * dv
    assert abs(ours - 1.0) < 1e-3
    assert abs(slide - U_DENS[1]) < 2e-3  # integral of p1 p2 p3 over the pose = E[trans_hat] = 2


def test_samples_match_the_pose_density_and_not_the_slide_density():
    n = 400_000
    s = motion.sample_motion_model_odometry(rng(12), np.zeros((n, 3)), U_SLIP, ALPHA_SLIP)
    edges_x, edges_y = np.arange(-0.4, 2.81, 0.1), np.arange(-1.8, 2.81, 0.1)
    hist, _, _ = np.histogram2d(s[:, 0], s[:, 1], [edges_x, edges_y])
    p_hist = hist / n
    pts, dv = _pose_grid(0.02, 60)
    ours = motion.pose_density(pts, U_SLIP, np.zeros(3), ALPHA_SLIP) * dv
    slide = motion.motion_model_odometry(pts, U_SLIP, np.zeros(3), ALPHA_SLIP) * dv
    ix = np.clip(np.digitize(pts[:, 0], edges_x) - 1, 0, len(edges_x) - 2)
    iy = np.clip(np.digitize(pts[:, 1], edges_y) - 1, 0, len(edges_y) - 2)
    p_ours = np.zeros_like(hist)
    p_slide = np.zeros_like(hist)
    np.add.at(p_ours, (ix, iy), ours)
    np.add.at(p_slide, (ix, iy), slide)
    tv_ours = 0.5 * np.abs(p_hist - p_ours / p_ours.sum()).sum()
    tv_slide = 0.5 * np.abs(p_hist - p_slide / p_slide.sum()).sum()
    assert tv_ours < 0.015  # sampling noise of 400 000 samples in about 1 500 bins
    assert tv_slide > 0.1


def test_sheet04_ex3_the_circle_center_from_two_poses_equals_the_one_from_the_velocities():
    g = rng(30)
    for _ in range(200):
        pose = np.array([*g.uniform(-3, 3, 2), g.uniform(-np.pi, np.pi)])
        v, w, dt = g.uniform(0.1, 2.0), g.choice([-1, 1]) * g.uniform(0.2, 2.0), g.uniform(0.1, 1.0)
        nxt = motion.velocity_move(pose, v, w, dt)
        assert np.allclose(motion.circle_center_from_poses(pose, nxt), motion.velocity_circle_center(pose, v, w))


# --- stage 3: world, ray casting, distance field -----------------------------------------------------

def _wall_grid():
    occ = np.zeros((100, 100), dtype=bool)
    occ[:, 80] = True  # x in [8.0, 8.1)
    occ[:, 10] = True  # x in [1.0, 1.1)
    return world.Grid(occ, 0.1)


def test_a_ray_stops_at_the_border_of_the_first_occupied_cell():
    g = _wall_grid()
    r = world.cast_rays(g, [2.03, 2.03], [5.05, 5.05], [0.0, np.pi], 20.0)
    assert np.allclose(r, [8.0 - 2.03, 2.03 - 1.1])


def test_a_ray_without_obstacle_returns_max_range_and_a_ray_in_a_wall_returns_zero():
    g = _wall_grid()
    assert world.cast_rays(g, 5.0, 5.0, np.pi / 2, 3.0) == pytest.approx(3.0)
    assert world.cast_rays(g, 8.05, 5.0, 0.3, 3.0) == 0.0


def test_ray_casting_equals_fine_ray_marching():
    g = world.office_world()
    p = g.random_free_poses(rng(13), 400)
    fast = world.cast_rays(g, p[:, 0], p[:, 1], p[:, 2], 8.0)
    step = 0.001
    t = np.arange(0.0, 8.0, step)
    xs = p[:, :1] + t[None] * np.cos(p[:, 2:3])
    ys = p[:, 1:2] + t[None] * np.sin(p[:, 2:3])
    row, col = g.to_cell(xs, ys)
    inside = g.inside(row, col)
    blocked = ~inside
    blocked[inside] = g.occ[row[inside], col[inside]]
    first = np.where(blocked.any(1), blocked.argmax(1) * step, 8.0)
    assert np.percentile(np.abs(fast - first), 99) <= step + 1e-9


def test_the_distance_field_equals_the_brute_force_nearest_obstacle_distance():
    g = world.office_world()
    occ_xy = g.cell_centers(g.occ)
    all_xy = g.cell_centers(np.ones_like(g.occ))
    brute, _ = cKDTree(occ_xy).query(all_xy)
    assert np.allclose(g.distance_field()[np.ones_like(g.occ)], brute, atol=1e-9)


def test_the_distance_field_equals_the_repo_esdf_on_a_one_layer_grid():
    from fundamentals.tsdf_mapping import esdf, tsdf  # noqa: PLC0415  (NumPy + SciPy only)

    g = world.office_world()
    h, w = g.shape
    vg = tsdf.VoxelGrid(np.zeros(3), g.res, (w, h, 1))
    vg.weight[:] = 1.0
    vg.distance[:] = np.where(g.occ.T[:, :, None], 0.0, 10 * g.res)  # occupied cells are ESDF "sites"
    field = esdf.esdf(vg, max_distance=100.0)[:, :, 0].T
    assert np.allclose(field, g.distance_field(), atol=1e-5)


def test_the_scanner_without_noise_returns_the_ray_cast():
    g = world.office_world()
    sc = world.Scanner(n_beams=90, sigma=0.0, p_random=0.0)
    pose = np.array([6.0, 4.9, 0.3])
    assert np.allclose(sc.measure(rng(14), g, pose), sc.expected(g, pose))


def test_the_office_road_map_keeps_half_a_meter_from_walls():
    g = world.office_world()
    for a, b in world.OFFICE_EDGES:
        assert world.segment_clearance(g, world.OFFICE_NODES[a], world.OFFICE_NODES[b]) >= 0.5, (a, b)


@pytest.mark.parametrize("seed", range(4))
def test_the_true_path_stays_in_free_space(seed):
    g = world.office_world()
    tr = world.follow_route(rng(seed), g, world.random_route(rng(100 + seed), 30), n_steps=150)
    assert g.in_region(tr.true_poses[:, 0], tr.true_poses[:, 1]).all()
    assert g.lookup_distance(tr.true_poses[:, 0], tr.true_poses[:, 1]).min() >= 0.15


def test_the_lime_room_is_the_grid_of_lime_lab_and_the_cone_adds_cells():
    plain, cone = world.lime_room_world(False), world.lime_room_world(True)
    assert plain.res == 0.05 and plain.shape == (108, 128)
    extra = cone.occ & ~plain.occ
    assert 30 <= extra.sum() <= 60  # a 0.34 m x 0.34 m cone at 0.05 m cells: about 7 x 7 cells
    cx, cy = cone.cell_centers(extra).mean(0)
    assert abs(cx - 1.2) < 0.05 and abs(cy + 0.3) < 0.05


# --- stage 4: sensor models (L07) --------------------------------------------------------------------

def test_sheet05_ex1_the_friend_is_more_likely_at_the_university():
    towers, sigma = np.array([[12.0, 4.0], [5.0, 7.0]]), np.sqrt([1.0, 1.5])  # variances 1 and 1.5
    d = np.array([3.9, 4.5])

    def likelihood(m):
        expected = np.linalg.norm(towers - np.asarray(m), axis=1)
        return float(np.prod(sampling.prob_normal(d - expected, sigma)))

    uni, home = likelihood([10.0, 8.0]), likelihood([6.0, 3.0])
    assert uni == pytest.approx(0.0979, abs=5e-5) and home == pytest.approx(0.0114, abs=5e-5)  # sheet 05 Ex 1a
    p_home = 0.7 * home / (0.7 * home + 0.3 * uni)  # Ex 1c: prior 0.7 home, 0.3 university
    assert p_home == pytest.approx(0.214, abs=1e-3)


@pytest.mark.parametrize("z_exp", [0.3, 3.0, 7.9])
def test_the_beam_model_is_a_probability_distribution(z_exp):
    m = sensor_models.BeamModel(max_range=8.0)
    z = np.linspace(0.0, 8.0, 800_001)[:-1]
    continuous = np.trapezoid(m.prob(z, z_exp), z)
    assert abs(continuous + m.z_max - 1.0) < 1e-4  # the point mass at z_max carries z_max


def test_both_models_prefer_the_true_pose():
    g = world.office_world()
    sc = world.Scanner(n_beams=60, sigma=0.0, p_random=0.0)
    truth = np.array([6.0, 4.9, 0.3])
    z = sc.measure(rng(15), g, truth)
    cands = truth + np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.1], [1.0, 0, 0]])
    for model in (sensor_models.BeamModel(), sensor_models.LikelihoodFieldModel()):
        ll = model.log_likelihood(g, cands, z, sc.angles)
        assert ll.argmax() == 0, type(model).__name__


def test_em_recovers_the_beam_parameters_and_never_lowers_the_likelihood():
    true = sensor_models.BeamModel(0.7, 0.15, 0.05, 0.10, sigma_hit=0.08, lambda_short=0.8, max_range=8.0)
    g = rng(16)
    z_exp = g.uniform(0.5, 7.5, 60_000)
    z = true.sample(g, z_exp)
    start = sensor_models.BeamModel(0.25, 0.25, 0.25, 0.25, sigma_hit=0.5, lambda_short=0.2, max_range=8.0)
    fit, hist = sensor_models.fit_beam_model(z, z_exp, start)
    assert np.all(np.diff(hist) >= -1e-6 * np.abs(hist[:-1]))
    assert np.allclose(fit.weights, true.weights, atol=0.01)
    assert abs(fit.sigma_hit / true.sigma_hit - 1) < 0.03
    assert abs(fit.lambda_short / true.lambda_short - 1) < 0.1


def test_max_range_readings_do_not_change_the_likelihood_field_ranking():
    g = world.office_world()
    sc = world.Scanner(n_beams=60, sigma=0.0, p_random=0.0)
    truth = np.array([6.0, 4.9, 0.3])
    z = sc.measure(rng(17), g, truth)
    p = g.random_free_poses(rng(18), 50)
    m = sensor_models.LikelihoodFieldModel()
    z2 = z.copy()
    z2[::5] = sc.max_range
    keep = np.ones_like(z, dtype=bool)
    keep[::5] = False
    a = m.log_likelihood(g, p, z2, sc.angles)
    b = m.log_likelihood(g, p, z[keep], sc.angles[keep])
    assert np.allclose(a - a.max(), b - b.max())


# --- stage 5: resampling (L09 p23-25, L15 p34-35) ----------------------------------------------------

SCHEMES = list(resampling.RESAMPLERS)


def _weights(k: int, n: int = 12, conc: float = 0.5) -> np.ndarray:
    return rng(200 + k).dirichlet(np.full(n, conc))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_each_scheme_is_unbiased_and_has_the_exact_count_variance(scheme):
    w, reps = _weights(0), 20_000
    g = rng(19)
    c = np.stack([resampling.counts(resampling.RESAMPLERS[scheme](g, w), len(w)) for _ in range(reps)])
    var = resampling.count_variance(w, scheme)
    se = np.sqrt(np.maximum(var, 1e-12) / reps)
    assert np.all(np.abs(c.mean(0) - len(w) * w) < 5 * se + 1e-9)
    assert np.allclose(c.var(0), var, rtol=0.08, atol=0.004)


def test_the_count_variance_order_is_systematic_stratified_multinomial_for_each_particle():
    for k in range(300):
        w = _weights(k, n=int(rng(k).integers(2, 60)), conc=float(rng(k).choice([0.05, 0.5, 5.0])))
        v = {s: resampling.count_variance(w, s) for s in SCHEMES}
        assert np.all(v["systematic"] <= v["stratified"] + 1e-8)
        assert np.all(v["stratified"] <= v["multinomial"] + 1e-8)
        assert np.all(v["systematic"] <= v["residual"] + 1e-8)
        assert np.all(v["residual"] <= v["multinomial"] + 1e-8)


def test_the_stratified_variance_formula_equals_the_full_overlap_sum():
    for k in range(50):
        w = _weights(k, n=30)
        assert np.allclose(resampling.count_variance(w, "stratified"),
                           resampling.count_variance_stratified_bruteforce(w))


def test_vectorized_systematic_resampling_equals_the_l09_p25_loop():
    for k in range(20):
        w = _weights(k, n=40)
        assert np.array_equal(resampling.systematic(rng(k), w), resampling.systematic_loop(rng(k), w))


def test_systematic_gives_floor_or_ceil_copies():
    for k in range(50):
        w = _weights(k, n=40)
        c = resampling.counts(resampling.systematic(rng(k), w), 40)
        assert np.all((c == np.floor(40 * w)) | (c == np.ceil(40 * w)))


def test_with_equal_weights_only_multinomial_loses_particles():
    n, w = 1000, np.full(1000, 1e-3)
    for s in ("stratified", "systematic", "residual"):
        assert np.unique(resampling.RESAMPLERS[s](rng(20), w)).size == n
    kept = np.unique(resampling.multinomial(rng(20), w)).size / n
    assert abs(kept - (1 - (1 - 1 / n) ** n)) < 0.03  # about 63.2 %


def test_n_eff_is_n_for_equal_weights_and_1_for_one_heavy_particle():
    assert resampling.n_eff(np.full(50, 0.02)) == pytest.approx(50)
    assert resampling.n_eff(np.eye(1, 50)[0]) == pytest.approx(1)


# --- stage 6: MCL ------------------------------------------------------------------------------------

def test_mcl_with_an_almost_exact_sensor_and_tiny_noise_tracks_the_truth():
    scanner = world.Scanner(n_beams=90, sigma=0.002, p_random=0.0)
    sc = mcl.make_scenario(1, n_steps=80, scanner=scanner, alpha_true=(0.002, 0.002, 0.002, 0.002))
    cfg = mcl.MCLConfig(n_particles=300, sensor="lf", alpha=(0.02, 0.02, 0.02, 0.02),
                        sensor_params=dict(sigma_hit=0.05, z_hit=0.95, z_rand=0.05))
    r = mcl.run_filter(cfg, sc, 0, init="tracking")
    assert r["pos_err"][5:].max() < 0.08
    assert r["ang_err"][5:].max() < 0.03


def test_the_estimate_picks_the_heavier_of_two_modes():
    p = np.vstack([np.tile([1.0, 1.0, 0.0], (60, 1)), np.tile([9.0, 1.0, 0.0], (40, 1))])
    est = mcl.estimate(p, np.full(100, 0.01))
    assert np.allclose(est, [1.0, 1.0, 0.0])
    assert abs(np.average(p[:, 0], weights=np.full(100, 0.01)) - 4.2) < 1e-9  # the plain mean is in a wall


def test_neff_gating_resamples_less_often_than_always():
    sc = mcl.make_scenario(2, n_steps=60)
    runs = {gate: mcl.run_filter(mcl.MCLConfig(n_particles=300, gating=gate), sc, 0, init="tracking")
            for gate in ("always", "neff")}
    assert runs["always"]["resampled"].all()
    assert runs["neff"]["resampled"].mean() < 0.9


def test_fixed_injection_replaces_the_expected_share_of_particles():
    g = world.office_world()
    f = mcl.MCL(mcl.MCLConfig(n_particles=4000, injection="fixed", inject_rate=0.25, gating="neff"), g,
                world.Scanner(), rng(21))
    f.init_tracking([6.0, 4.9, 0.0], 0.01, 0.01)
    z = world.Scanner(sigma=0.0, p_random=0.0).measure(rng(22), g, np.array([6.0, 4.9, 0.0]))
    info = f.step(np.zeros(3), z)
    assert abs(info["n_injected"] / 4000 - 0.25) < 0.03
    assert f.w.sum() == pytest.approx(1.0)
    far = np.linalg.norm(f.particles[:, :2] - [6.0, 4.9], axis=1) > 1.0
    assert far.mean() > 0.18  # most injected particles land far away


def test_augmented_mcl_injects_after_a_kidnap_and_not_before():
    sc = mcl.make_scenario(3, n_steps=90, kidnap_at=50)
    r = mcl.run_filter(mcl.MCLConfig(n_particles=1000, injection="augmented"), sc, 0, init="tracking")
    assert r["p_inject"][5:50].max() < 0.05
    assert r["p_inject"][50:60].max() > 0.2
