"""Tests of sheet 08 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise."""

import numpy as np
import pytest

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: counting model
def test_ex1_beliefs_after_the_first_three_readings(mod):
    """Table of solution 08 p1: hits/misses c0 0/3, c1 1/2, c2 1/1, c3 1/0."""
    b = mod.counting_beliefs([1, 2, 3], 4)
    np.testing.assert_allclose(b, [0.0, 1.0 / 3.0, 0.5, 1.0])


def test_ex1_cells_behind_the_beam_end_get_no_count(mod):
    b = mod.counting_beliefs([1], 4)
    assert b[0] == 0.0 and b[1] == 1.0
    assert np.isnan(b[2]) and np.isnan(b[3])
    assert np.all(mod.counting_beliefs([4], 4) == 0.0)          # the beam left the grid: four misses


def test_ex1_the_last_reading_is_cell_2(mod):
    """Sheet08.pdf p1, Ex 1: the only fourth reading that gives (0, 1/4, 2/3, 1) ends in c2 (solution 08 p2: z_t3 = 2)."""
    assert mod.find_last_reading(helpers.COUNTING_BELIEFS, helpers.COUNTING_FIRST_READINGS, 4) == [2]
    assert mod.find_last_reading([0.5, 0.5, 0.5, 0.5], [1, 2, 3], 4) == []


# ---------------------------------------------------------------- Ex 2: log odds and the 1D map
def test_ex2_logodds_round_trip(mod):
    p = np.linspace(0.01, 0.99, 50)
    np.testing.assert_allclose(mod.logodds_to_prob(mod.prob_to_logodds(p)), p, atol=1e-12)
    assert mod.prob_to_logodds(0.5) == pytest.approx(0.0)
    assert mod.prob_to_logodds(0.3) == pytest.approx(-mod.prob_to_logodds(0.7))   # odds 3:7 and 7:3


def test_ex2_inverse_model_has_three_regions(mod):
    """Sheet text: before the reading 0.3, up to 20 cm behind it 0.6, further behind no update (NaN)."""
    p = mod.inverse_sensor_model_1d(helpers.CELLS_CM, 101.0)
    c = helpers.CELLS_CM
    assert np.all(p[c < 101] == 0.3)
    assert np.all(p[(c > 101) & (c <= 121)] == 0.6)
    assert np.all(np.isnan(p[c > 121]))


def test_ex2_cell_size_10_marks_the_cell_that_holds_the_reading(mod):
    """The code of solution 08 p3: cell 100 covers [100, 110) and holds the reading 101, so it is occupied."""
    c = helpers.CELLS_CM
    p0 = mod.inverse_sensor_model_1d(c, 101.0, cell_size=0.0)
    p10 = mod.inverse_sensor_model_1d(c, 101.0, cell_size=10.0)
    assert p0[c == 100][0] == 0.3 and p10[c == 100][0] == 0.6
    np.testing.assert_array_equal(np.isnan(p0), np.isnan(p10))


def test_ex2_map_of_the_sheet(mod):
    """Cell 0: ten free updates, l = 10 log(3/7). Cells 180-200: never updated, p = 0.5.
    Cell 150: free for the reading 151 under the sheet text (0.3), occupied with cell_size 10 (0.6)."""
    c = helpers.CELLS_CM
    log_odds = mod.occupancy_grid_mapping_1d(c, helpers.READINGS_CM)
    assert log_odds[0] == pytest.approx(10 * np.log(3.0 / 7.0))
    np.testing.assert_allclose(log_odds[c >= 180], 0.0)
    p_text = mod.logodds_to_prob(log_odds)
    p_code = mod.logodds_to_prob(mod.occupancy_grid_mapping_1d(c, helpers.READINGS_CM, cell_size=10.0))
    assert p_text[c == 150][0] == pytest.approx(0.3) and p_code[c == 150][0] == pytest.approx(0.6)
    assert p_code[c == 130][0] == pytest.approx(0.391, abs=1e-3)     # official figure, solution 08 p4: about 0.39
    assert np.argmax(p_code) == list(c).index(110.0)                # official figure: the peak is at 110 cm


def test_ex2_prior_other_than_one_half_enters_each_update(mod):
    """With prior 0.2 a cell that no reading updates keeps l0; one free update gives l0 + (l(0.3) - l0) = l(0.3)."""
    log_odds = mod.occupancy_grid_mapping_1d(np.array([0.0, 500.0]), [100.0], prior=0.2)
    assert log_odds[0] == pytest.approx(np.log(0.3 / 0.7))
    assert log_odds[1] == pytest.approx(np.log(0.2 / 0.8))


# ---------------------------------------------------------------- Ex 3: the order does not matter
def test_ex3_closed_form_equals_the_recursive_update(mod):
    c, z = helpers.CELLS_CM, helpers.READINGS_CM
    P = np.array([mod.inverse_sensor_model_1d(c, zi) for zi in z])
    np.testing.assert_allclose(mod.logodds_closed_form(P), mod.occupancy_grid_mapping_1d(c, z), atol=1e-12)
    P2 = np.array([mod.inverse_sensor_model_1d(c, zi) for zi in z[:3]])
    np.testing.assert_allclose(mod.logodds_closed_form(P2, prior=0.3), mod.occupancy_grid_mapping_1d(c, z[:3], prior=0.3), atol=1e-12)


def test_ex3_order_of_the_readings_does_not_change_the_map(mod):
    """200 random orders, also with random readings. Floating-point sums differ only in the last bits (< 1e-12)."""
    rng = np.random.default_rng(0)
    c = helpers.CELLS_CM
    for _ in range(200):
        z = rng.uniform(0.0, 220.0, size=12)
        ref = mod.occupancy_grid_mapping_1d(c, z, prior=0.4)
        np.testing.assert_allclose(mod.occupancy_grid_mapping_1d(c, z[rng.permutation(12)], prior=0.4), ref, atol=1e-12)


def test_ex3_clamping_the_log_odds_breaks_the_order_independence(mod):
    """Many maps clamp l to [l_min, l_max] after each update (OccupancyGrid2D of isaac-sim/lime_lab/mapping.py does).
    Clamping is not a sum, so the proof fails: two orders of the same updates give different maps."""
    up, down = mod.prob_to_logodds(0.9), mod.prob_to_logodds(0.1)          # +2.197 and -2.197

    def clamped(seq):
        log_odds = 0.0
        for d in seq:
            log_odds = float(np.clip(log_odds + d, -2.0, 2.0))
        return log_odds

    assert clamped([up, up, down]) == pytest.approx(2.0 + down)            # -0.197
    assert clamped([down, up, up]) == pytest.approx(2.0)
    assert up + up + down == pytest.approx(down + up + up)                 # without clamping: equal


# ---------------------------------------------------------------- Ex 4 (ours): 2D grid
def _is_line(cells, start, end):
    cells = np.asarray(cells)
    n = max(abs(end[0] - start[0]), abs(end[1] - start[1]))
    steps = np.abs(np.diff(cells, axis=0))
    return (len(cells) == n + 1 and tuple(cells[0]) == tuple(start) and tuple(cells[-1]) == tuple(end)
            and np.all(steps.max(axis=1) == 1))


def test_ex4_ray_cells_of_simple_lines(mod):
    np.testing.assert_array_equal(mod.ray_cells((2, 3), (2, 7)), [[2, 3], [2, 4], [2, 5], [2, 6], [2, 7]])
    np.testing.assert_array_equal(mod.ray_cells((0, 0), (3, 3)), [[0, 0], [1, 1], [2, 2], [3, 3]])
    np.testing.assert_array_equal(mod.ray_cells((5, 5), (5, 5)), [[5, 5]])
    np.testing.assert_array_equal(mod.ray_cells((4, 0), (0, 0)), [[4, 0], [3, 0], [2, 0], [1, 0], [0, 0]])


def test_ex4_ray_cells_are_a_bresenham_line(mod):
    """Random lines: n + 1 cells, 8-connected, and each cell within half a cell of the true line on the short axis."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        a, b = rng.integers(-30, 30, 2), rng.integers(-30, 30, 2)
        cells = np.asarray(mod.ray_cells(a, b))
        assert _is_line(cells, a, b)
        d = b - a
        n = max(abs(d[0]), abs(d[1]))
        if n:
            t = np.arange(n + 1) / n
            assert np.all(np.abs(cells - (a + np.outer(t, d))) <= 0.5 + 1e-9)


def test_ex4_one_beam_gives_free_cells_and_one_occupied_end(mod):
    geo = helpers.GridGeometry.from_bounds(0.0, 2.0, 0.0, 1.0, 0.1)   # 10 rows, 20 columns
    free, occ = mod.scan_cells(geo, (0.05, 0.55, 0.0), [1.0], [0.0], max_range=5.0)
    np.testing.assert_array_equal(occ, [[5, 10]])                     # end point x = 1.05 m lies in column 10
    np.testing.assert_array_equal(np.sort(free[:, 1]), np.arange(10))
    assert np.all(free[:, 0] == 5)
    free, occ = mod.scan_cells(geo, (0.05, 0.55, 0.0), [5.0], [0.0], max_range=5.0)   # max range: no hit
    assert len(occ) == 0 and free[:, 1].max() == 19                   # free up to the border, nothing outside


def test_ex4_occupied_wins_and_each_cell_once(mod):
    """Beam 1 ends in a cell that beam 2 passes through: the cell is occupied, and no cell is listed twice."""
    geo = helpers.GridGeometry.from_bounds(0.0, 2.0, 0.0, 2.0, 0.1)
    free, occ = mod.scan_cells(geo, (0.05, 0.05, 0.0), [0.5, 1.0, 1.0], [0.0, 0.0, 0.0], max_range=3.0)
    flat_free = set(map(tuple, free))
    assert (0, 5) in set(map(tuple, occ)) and (0, 5) not in flat_free
    assert len(flat_free) == len(free)


def test_ex4_scan_cells_equal_the_union_of_ray_cells(mod):
    """scan_cells must give the same cells as one ray_cells call per beam (the solution vectorizes over beams)."""
    geo = helpers.GridGeometry.from_bounds(-0.5, 6.5, -0.5, 5.5, 0.05)
    pose = np.array([1.3, 2.2, 0.4])
    angles = np.linspace(-np.pi, np.pi, 90, endpoint=False)
    ranges = helpers.simulate_scan(pose, helpers.room_segments(), angles)
    free, occ = mod.scan_cells(geo, pose, ranges, angles, helpers.LASER_MAX_RANGE)
    start = geo.world_to_cell(pose[:2])
    want_free, want_occ = set(), set()
    for r, a in zip(ranges, angles):
        end = geo.world_to_cell(pose[:2] + r * np.array([np.cos(pose[2] + a), np.sin(pose[2] + a)]))
        cells = [tuple(c) for c in mod.ray_cells(start, end) if geo.inside(np.asarray(c))]
        want_free.update(cells[:-1] if tuple(end) == cells[-1] else cells)
        if r < helpers.LASER_MAX_RANGE and geo.inside(end):
            want_occ.add(tuple(end))
    assert set(map(tuple, occ)) == want_occ
    assert set(map(tuple, free)) == want_free - want_occ


def test_ex4_room_map_from_known_poses(mod):
    """40 scans of a simulated room: the map finds the walls, and its free cells are free.

    Fixed seed, so the test is deterministic. Our solution scores 1.0 and 1.0 (run.py: 80 scans)."""
    geo = helpers.GridGeometry.from_bounds(-0.5, 6.5, -0.5, 5.5, 0.05)
    segs = helpers.room_segments()
    angles = np.linspace(-np.pi, np.pi, 180, endpoint=False)
    rng = np.random.default_rng(2)
    L = helpers.empty_logodds(geo)
    before = L.copy()
    for pose in helpers.loop_poses(40):
        L_new = mod.integrate_scan(L, geo, pose, helpers.simulate_scan(pose, segs, angles, rng=rng), angles, helpers.LASER_MAX_RANGE)
        assert L_new is not L
        L = L_new
    np.testing.assert_array_equal(before, helpers.empty_logodds(geo))     # the input map stays unchanged
    s = helpers.map_scores(L, helpers.truth_occupancy(geo, segs))
    assert s["occupied_precision"] > 0.95 and s["wall_recall"] > 0.9 and s["free_error"] < 0.01


def test_ex4_order_of_the_scans_does_not_change_the_2d_map(mod):
    geo = helpers.GridGeometry.from_bounds(-0.5, 6.5, -0.5, 5.5, 0.1)
    segs = helpers.room_segments()
    angles = np.linspace(-np.pi, np.pi, 120, endpoint=False)
    poses = helpers.loop_poses(12)
    scans = [helpers.simulate_scan(p, segs, angles) for p in poses]
    maps = []
    for order in (range(12), range(11, -1, -1)):
        L = helpers.empty_logodds(geo)
        for k in order:
            L = mod.integrate_scan(L, geo, poses[k], scans[k], angles, helpers.LASER_MAX_RANGE)
        maps.append(L)
    np.testing.assert_allclose(maps[0], maps[1], atol=1e-12)
