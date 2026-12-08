"""Tests of the LiDAR-inertial odometry lesson. They need numpy and pytest only.

    pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry
"""

import numpy as np
import pytest

from fundamentals.lidar_inertial_odometry import eskf, odometry, residuals, scene, so3, voxelize
from fundamentals.lidar_inertial_odometry.voxel_map import ALL_27, VoxelMap, fit_planes

IDEAL_IMU = scene.ImuNoise(0.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def numeric_jacobian(f, x0, n, h=1e-6):
    """Central differences of f(delta) at delta = 0 for a delta with n components."""
    J = np.zeros((np.size(x0), n))
    for k in range(n):
        d = np.zeros(n)
        d[k] = h
        J[:, k] = (np.ravel(f(d)) - np.ravel(f(-d))) / (2 * h)
    return J


# ------------------------------------------------------------------------------------ rotations


def test_exp_and_log_are_inverse():
    rng = np.random.default_rng(0)
    for _ in range(20):
        phi = rng.normal(size=3)
        phi *= rng.uniform(0.0, 3.0) / np.linalg.norm(phi)     # the angle stays below pi
        np.testing.assert_allclose(so3.log(so3.exp(phi)), phi, atol=1e-10)
    np.testing.assert_allclose(so3.exp(np.zeros(3)), np.eye(3))


def test_right_jacobian_against_finite_differences():
    phi = np.array([0.3, -0.5, 0.2])
    numeric = numeric_jacobian(lambda d: so3.log(so3.exp(phi).T @ so3.exp(phi + d)), np.zeros(3), 3)
    np.testing.assert_allclose(so3.right_jacobian(phi), numeric, atol=1e-7)
    np.testing.assert_allclose(so3.right_jacobian(phi) @ so3.right_jacobian_inv(phi), np.eye(3), atol=1e-12)


# ------------------------------------------------------------------------------------ residuals


def _random_pose(rng):
    return so3.exp(rng.normal(size=3) * 0.4), rng.normal(size=3)


def test_plane_residual_jacobian_against_finite_differences():
    rng = np.random.default_rng(1)
    R, t = _random_pose(rng)
    p = rng.normal(size=(7, 3)) * 3.0
    normal = rng.normal(size=(7, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    center = rng.normal(size=(7, 3))
    z, H = residuals.plane_residual(R, t, p, normal, center)
    numeric = numeric_jacobian(
        lambda d: residuals.plane_residual(R @ so3.exp(d[3:]), t + d[:3], p, normal, center)[0], z, 6)
    np.testing.assert_allclose(H, numeric, atol=1e-7)
    assert np.abs(H[:, 3:]).max() > 0.1   # the rotation part is not zero by accident


def test_point_residual_jacobian_against_finite_differences():
    rng = np.random.default_rng(2)
    R, t = _random_pose(rng)
    p = rng.normal(size=(7, 3)) * 3.0
    target = p @ R.T + t + rng.normal(size=(7, 3)) * 0.2
    z, H, u = residuals.point_residual(R, t, p, target)
    numeric = numeric_jacobian(
        lambda d: residuals.point_residual(R @ so3.exp(d[3:]), t + d[:3], p, target)[0], z, 6)
    np.testing.assert_allclose(H, numeric, atol=1e-6)
    np.testing.assert_allclose(z, np.linalg.norm(p @ R.T + t - target, axis=1))
    np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1.0)


def test_point_variance_follows_the_paper_formula():
    R = np.eye(3)
    cov = np.diag([1e-4, 4e-4, 9e-4])[None]
    u = np.array([[0.0, 1.0, 0.0]])
    args = (R, cov, cov, u, np.array([4]), np.array([20]), 0.5)
    np.testing.assert_allclose(residuals.point_variance(*args, lambda_po=0.05), 0.05 * (8e-4 + 4 * 0.25 / 20))
    np.testing.assert_allclose(residuals.point_variance(*args, lambda_po=0.05, use_disc=False), 0.05 * 8e-4)
    # fewer evaluated points: a larger variance
    sparse = residuals.point_variance(R, cov, cov, u, np.array([4]), np.array([2]), 0.5, 0.05)
    assert sparse > residuals.point_variance(*args, lambda_po=0.05)


def test_condition_number_of_a_corridor_is_large():
    """Walls and floor constrain y and z. Nothing constrains x until point residuals come in."""
    rng = np.random.default_rng(3)
    normals = np.repeat(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), 50, axis=0) + rng.normal(size=(100, 3)) * 1e-3
    p = rng.normal(size=(100, 3))
    H_planes = np.concatenate([normals, np.cross(p, normals)], axis=1)
    directions = rng.normal(size=(20, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    H_points = np.concatenate([directions, np.cross(p[:20], directions)], axis=1)
    cond_planes = residuals.condition_numbers(H_planes)[0]
    cond_hybrid = residuals.condition_numbers(np.concatenate([H_planes, H_points]))[0]
    assert cond_planes > 1e4
    assert cond_hybrid < 50


# ------------------------------------------------------------------------------------ filter


def _random_state(rng):
    return eskf.State(so3.exp(rng.normal(size=3) * 0.3), rng.normal(size=3), rng.normal(size=3),
                      rng.normal(size=3) * 0.01, rng.normal(size=3) * 0.1, np.array([0.1, -0.2, -9.8]))


def test_boxplus_and_boxminus_are_inverse():
    rng = np.random.default_rng(4)
    x = _random_state(rng)
    d = rng.normal(size=18) * 0.1
    np.testing.assert_allclose(eskf.boxminus(eskf.boxplus(x, d), x), d, atol=1e-12)


def test_propagation_jacobian_against_finite_differences():
    rng = np.random.default_rng(5)
    x = _random_state(rng)
    gyro, accel, dt = np.array([0.3, -0.2, 0.5]), np.array([0.5, -1.0, 9.6]), 0.01
    nominal, P = eskf.propagate(x, np.zeros((18, 18)), gyro, accel, dt)

    def moved(d):
        return eskf.boxminus(eskf.propagate(eskf.boxplus(x, d), np.zeros((18, 18)), gyro, accel, dt)[0], nominal)

    F = numeric_jacobian(moved, np.zeros(18), 18)
    _, P1 = eskf.propagate(x, np.eye(18), gyro, accel, dt, eskf.ImuModel(0.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(P1, F @ F.T, atol=1e-7)   # with P = I and no noise, P1 = F F^T


def test_ideal_imu_follows_the_true_path():
    motion = scene.Motion(distance=6.0, speed=1.5)
    imu = scene.imu_samples(motion, 200.0, IDEAL_IMU, np.random.default_rng(0))
    odo = odometry.Odometry()
    assert odo._initialize(imu[imu[:, 0] <= 0.6], 0.6)
    odo._propagate(imu[(imu[:, 0] > 0.6) & (imu[:, 0] <= 5.0)], 5.0)
    np.testing.assert_allclose(odo.x.p, motion.position(5.0) - motion.position(0.0), atol=2e-3)
    np.testing.assert_allclose(odo.x.R, motion.rotation(5.0), atol=2e-4)


def test_iterated_update_equals_kalman_update_for_a_linear_measurement():
    rng = np.random.default_rng(6)
    x = _random_state(rng)
    A = rng.normal(size=(18, 18))
    P = A @ A.T * 1e-3 + np.eye(18) * 1e-4
    H = np.zeros((3, 6))
    H[:, :3] = np.eye(3)
    measured = x.p + np.array([0.05, -0.02, 0.01])
    var = np.array([1e-3, 2e-3, 5e-4])
    new, P_new, passes = eskf.iterated_update(x, P, lambda s: (s.p - measured, H, 1.0 / var))
    H18 = np.zeros((3, 18))
    H18[:, :3] = np.eye(3)
    K = P @ H18.T @ np.linalg.inv(H18 @ P @ H18.T + np.diag(var))
    np.testing.assert_allclose(eskf.boxminus(new, x), K @ (measured - x.p), atol=1e-6)
    # The filter gives the covariance in the tangent space of the new rotation.
    T = np.eye(18)
    T[3:6, 3:6] = so3.right_jacobian(eskf.boxminus(new, x)[3:6])
    np.testing.assert_allclose(P_new, T @ (np.eye(18) - K @ H18) @ P @ T.T, atol=1e-7)


def test_iterated_update_lowers_the_cost_with_plane_residuals():
    rng = np.random.default_rng(7)
    truth = eskf.State(so3.exp(np.array([0.02, -0.03, 0.05])), np.array([0.1, -0.05, 0.08]))
    normals = rng.normal(size=(60, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    p = rng.normal(size=(60, 3)) * 4.0
    centers = p @ truth.R.T + truth.p     # each plane goes through the true world point
    weights = np.full(60, 1.0 / 0.01**2)

    def measure(x):
        z, H = residuals.plane_residual(x.R, x.p, p, normals, centers)
        return z, H, weights

    prior = eskf.State()
    P = np.eye(18) * 1e-2
    new, P_new, passes = eskf.iterated_update(prior, P, measure, max_iterations=8)
    assert eskf.map_cost(new, prior, P, measure(new)[0], weights) < 1e-3 * eskf.map_cost(prior, prior, P, measure(prior)[0], weights)
    np.testing.assert_allclose(new.p, truth.p, atol=2e-3)
    np.testing.assert_allclose(so3.log(truth.R.T @ new.R), 0.0, atol=1e-3)
    assert np.all(np.diag(P_new)[:6] < np.diag(P)[:6])


# ------------------------------------------------------------------------------------ voxelization


def test_voxel_downsample_returns_the_mean_of_each_voxel():
    points = np.array([[0.1, 0.1, 0.1], [0.3, 0.3, 0.3], [0.9, 0.1, 0.1], [-0.1, 0.1, 0.1]])
    out = voxelize.voxel_downsample(points, 0.5)
    assert len(out) == 3
    assert any(np.allclose(row, [0.2, 0.2, 0.2]) for row in out)


def test_setpoint_and_gain_schedule_match_the_paper():
    cfg = voxelize.VoxelizerConfig()
    assert voxelize.setpoint(0.0, cfg) == 1000
    assert voxelize.setpoint(30.0, cfg) == 4000 and voxelize.setpoint(80.0, cfg) == 4000
    assert voxelize.setpoint(15.0, cfg) == pytest.approx(1000 + 3000 * 0.75)
    values = [voxelize.setpoint(m, cfg) for m in np.linspace(0, 30, 31)]
    assert np.all(np.diff(values) > 0)
    # the example of the paper: phi = 0.1 and psi = 0.9 give the geometric mean 0.30
    n_desired, dt = 2000.0, 0.1
    k_p, _ = voxelize.gains(3.0, 0.9 * 0.1 * n_desired, 0.0, n_desired, dt, cfg)
    assert (k_p - cfg.kp[0]) / (cfg.kp[1] - cfg.kp[0]) == pytest.approx(np.sqrt(0.1 * 0.9))
    assert np.sqrt(0.1 * 0.9) == pytest.approx(0.30)
    # no error: the smallest gains. large error in a large scene: the largest gains
    assert voxelize.gains(50.0, 0.0, 0.0, 4000.0, dt, cfg) == (cfg.kp[0], cfg.kd[0])
    assert voxelize.gains(50.0, 4000.0, 1e9, 4000.0, dt, cfg) == pytest.approx((cfg.kp[1], cfg.kd[1]))


def test_controller_moves_the_leaf_in_the_right_direction_and_settles():
    room = scene.room_scene()
    lidar = scene.Lidar()
    motion = scene.Motion(distance=0.001, speed=0.001, sway=0.0)
    points, _ = scene.scan(room, motion, lidar, 0.0, np.random.default_rng(0))
    for start, direction in ((0.05, 1.0), (0.9, -1.0)):   # too many points: grow. too few: shrink
        vox = voxelize.ScaleAwareVoxelizer(voxelize.VoxelizerConfig(d_init=start))
        step = vox.step(points, 0.1)
        assert np.sign(step.leaf - start) == direction
        assert np.sign(step.error) == -direction
    vox = voxelize.ScaleAwareVoxelizer()
    for _ in range(150):
        step = vox.step(points, 0.1)
    assert abs(len(step.estimation) - step.setpoint) / step.setpoint < 0.1
    assert len(step.mapping) > len(step.estimation)       # the map level is finer
    fixed = voxelize.ScaleAwareVoxelizer(voxelize.VoxelizerConfig(adaptive=False, d_init=0.3))
    assert fixed.step(points, 0.1).leaf == 0.3


def test_tracking_metrics_are_the_paper_definitions():
    m = voxelize.tracking_metrics([1000, 1500, 900], [1000, 1000, 1000], 0.1)
    assert m["iae"] == pytest.approx((0 + 500 + 100) * 0.1)
    assert m["overshoot"] == pytest.approx(0.5)
    assert voxelize.tracking_metrics([900], [1000], 0.1)["overshoot"] == 0.0


# ------------------------------------------------------------------------------------ map and search


def _plane_points(rng, count, sigma, normal=(0.0, 0.0, 1.0)):
    normal = np.asarray(normal) / np.linalg.norm(normal)
    basis = np.linalg.svd(normal[None])[2][1:]
    uv = rng.uniform(-0.25, 0.25, size=(count, 2))
    return uv @ basis + rng.normal(size=(count, 1)) * sigma * normal


def test_plane_fit_and_its_covariance_against_monte_carlo():
    rng = np.random.default_rng(8)
    sigma, K, trials = 0.01, 20, 4000
    clean = _plane_points(rng, K, 0.0)
    noisy = clean[None] + rng.normal(size=(trials, K, 3)) * sigma
    covs = np.broadcast_to(np.eye(3) * sigma**2, (trials, K, 3, 3))
    views = np.broadcast_to(np.array([0.0, 0.0, -1.0]), (trials, K, 3))
    is_plane, normal, center, plane_cov, radius, lam = fit_planes(noisy, covs, np.full(trials, K), 1e-3, 4e-3, views)
    assert is_plane.all()
    normal = normal * np.sign(normal[:, 2:3])
    assert np.abs(normal[:, 2]).min() > 0.99
    measured = np.cov(np.concatenate([normal[:, :2], center[:, 2:3]], axis=1).T)   # the uncertain directions
    predicted = plane_cov.mean(axis=0)[np.ix_([0, 1, 5], [0, 1, 5])]
    np.testing.assert_allclose(np.diag(predicted), np.diag(measured), rtol=0.15)


def test_blob_line_and_edge_on_set_are_no_planes():
    rng = np.random.default_rng(9)
    eye = np.broadcast_to(np.eye(3) * 1e-4, (1, 20, 3, 3))
    front = np.broadcast_to(np.array([0.0, 0.0, -1.0]), (1, 20, 3))
    plane = _plane_points(rng, 20, 0.005)[None]
    blob = rng.uniform(-0.2, 0.2, size=(1, 20, 3))
    line = np.linspace(-0.2, 0.2, 20)[None, :, None] * np.array([1.0, 0.0, 0.0]) + rng.normal(size=(1, 20, 3)) * 0.003
    counts = np.array([20])
    assert fit_planes(plane, eye, counts, 1e-3, 4e-3, front)[0][0]
    assert not fit_planes(blob, eye, counts, 1e-3, 4e-3, front)[0][0]
    assert not fit_planes(line, eye, counts, 1e-3, 4e-3, front)[0][0]
    side = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (1, 20, 3))      # the sensor looks along the plane
    assert not fit_planes(plane, eye, counts, 1e-3, 4e-3, side)[0][0]


def _random_map(rng, count=6000, spacing=0.0):
    world = VoxelMap(root=0.5, max_points=32, spacing=spacing)
    points = rng.uniform(-2.0, 2.0, size=(count, 3))
    world.insert(points, np.broadcast_to(np.eye(3) * 1e-4, (count, 3, 3)).copy(), np.array([0.0, 0.0, 10.0]))
    return world, points


def test_number_of_candidate_voxels_is_1_2_4_or_8():
    world, _ = _random_map(np.random.default_rng(10))
    query = np.array([[0.25, 0.25, 0.25],      # middle of the voxel
                      [0.45, 0.25, 0.25],      # near one face
                      [0.45, 0.05, 0.25],      # near an edge
                      [0.45, 0.05, 0.45]])     # near a corner
    index, gap2 = world.candidates(query)
    assert ((index >= 0).sum(axis=1) == [1, 2, 4, 8]).all()
    assert gap2[1, 1] == pytest.approx(0.05**2)                       # distance to the face
    assert gap2[2, 4] == pytest.approx(0.05**2 + 0.05**2)             # distance to the edge
    assert gap2[3, 7] == pytest.approx(3 * 0.05**2)                   # distance to the corner


def test_pruned_search_is_exact_on_its_candidates_and_cheaper():
    rng = np.random.default_rng(11)
    world, points = _random_map(rng)
    query = rng.uniform(-1.5, 1.5, size=(500, 3))
    index, gap2 = world.candidates(query)
    plain = world.nearest(query, index, gap2, 0.5, prune=False)
    pruned = world.nearest(query, index, gap2, 0.5, prune=True)
    np.testing.assert_array_equal(plain[0], pruned[0])
    np.testing.assert_allclose(plain[3], pruned[3])
    assert pruned[5].sum() < plain[5].sum()             # fewer points evaluated
    # against all stored points: the 27-voxel search is exact inside tau, the candidate rule nearly always
    stored = np.concatenate([world.points[k, : world.count[k]] for k in range(world.size)])
    brute = np.sqrt(((query[:, None, :] - stored[None]) ** 2).sum(-1).min(axis=1))
    full = world.nearest(query, *world.fixed_candidates(query, ALL_27), 0.5, prune=False)
    np.testing.assert_allclose(np.sqrt(full[3]), np.minimum(brute, 0.5), atol=1e-12)
    assert np.mean(np.abs(pruned[3] - full[3]) < 1e-12) > 0.95


def test_map_does_not_store_copies_of_a_point():
    world = VoxelMap(root=0.5)
    points = np.random.default_rng(12).uniform(0.0, 0.5, size=(10, 3))
    covs = np.broadcast_to(np.eye(3) * 1e-4, (10, 3, 3)).copy()
    for _ in range(5):
        world.insert(points + 1e-3, covs, np.zeros(3))
    assert world.count[: world.size].sum() <= 10


# ------------------------------------------------------------------------------------ whole cycle


def test_deskew_puts_the_points_back_on_the_walls():
    room = scene.room_scene((8.0, 6.0, 3.0))
    motion = scene.Motion(start=(-2.0, 0.0, 1.2), distance=4.0, speed=2.0, rest=0.6)
    lidar = scene.Lidar(range_sigma=0.0)
    seq = scene.record(room, motion, lidar, seed=0, imu_noise=IDEAL_IMU)
    odo = odometry.Odometry()
    i = 20                                                # the sensor moves at about 1.3 m/s
    assert odo._initialize(seq.imu[seq.imu[:, 0] <= 0.6], 0.6)
    odo._propagate(seq.imu[(seq.imu[:, 0] > 0.6) & (seq.imu[:, 0] <= seq.t_begin[i])], seq.t_begin[i])
    track = odo._propagate(scene.imu_between(seq.imu, seq.t_begin[i], seq.t_end[i]), seq.t_end[i])
    deskewed = odo._deskew(seq.scans[i], seq.t_begin[i] + seq.offsets[i], track)

    def wall_distance(points_sensor):
        world = points_sensor @ seq.true_R[i].T + seq.true_p[i]
        gaps = np.concatenate([world - room.shell_lo, room.shell_hi - world], axis=1)
        return np.abs(gaps).min(axis=1)

    assert wall_distance(seq.scans[i]).max() > 0.05       # the raw scan is bent by the motion
    assert wall_distance(deskewed).max() < 0.005


@pytest.mark.parametrize("metric", ["plane", "hybrid"])
def test_odometry_in_a_room(metric):
    room = scene.room_scene((8.0, 6.0, 3.0))
    motion = scene.Motion(start=(-1.5, 0.0, 1.2), distance=3.0, speed=1.0)
    seq = scene.record(room, motion, scene.Lidar(), seed=0)
    outs = odometry.run(seq, odometry.Config(metric=metric))
    _, error = scene.position_errors(outs, seq)
    assert np.sqrt((error**2).sum(axis=1).mean()) < 0.05
    last = outs[-1]
    np.testing.assert_allclose(so3.log(seq.true_R[-1].T @ last["R"]), 0.0, atol=0.01)
    assert 0.02 < last["leaf"] < 1.0 and last["plane_matches"] > 500
