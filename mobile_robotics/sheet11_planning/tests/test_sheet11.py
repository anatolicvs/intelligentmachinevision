"""Tests of sheet 11 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise.

The random maps are seeded. No test here has a false-failure probability: each one checks exact facts.
"""

import dataclasses
import math

import numpy as np
import pytest
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import dijkstra

from mobile_robotics import course

helpers = course.sibling(course.ROOT / "sheet11_planning", "helpers")


def reference_edge_cost(parent, child, occ, threshold=0.5, weight=10.0):
    """Our independent edge cost for the reference solutions in this file."""
    (px, py), (cx, cy) = (int(parent[0]), int(parent[1])), (int(child[0]), int(child[1]))
    o = occ[cx, cy]
    return math.inf if o >= threshold else math.hypot(cx - px, cy - py) + weight * o


def scipy_costs_from(occ, start):
    """Optimal path costs from `start` with SciPy's Dijkstra on an independent graph."""
    nx, ny = occ.shape
    graph = lil_matrix((nx * ny, nx * ny))
    for x in range(nx):
        for y in range(ny):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    a, b = x + dx, y + dy
                    if (dx or dy) and 0 <= a < nx and 0 <= b < ny:
                        c = reference_edge_cost((x, y), (a, b), occ)
                        if math.isfinite(c):
                            graph[x * ny + y, a * ny + b] = c
    return dijkstra(graph.tocsr(), indices=start[0] * ny + start[1]).reshape(nx, ny)


def argmin_search(mod, occ, start, goal, factor):
    """The framework's loop in our words: argmin over the whole map each time (slow, but no heap)."""
    costs = np.full(occ.shape, np.inf)
    closed = np.zeros(occ.shape, bool)
    predecessors = -np.ones(occ.shape + (2,), int)
    h = np.zeros(occ.shape)
    if factor:
        for x in range(occ.shape[0]):
            for y in range(occ.shape[1]):
                h[x, y] = factor * mod.get_heuristic((x, y), goal)
    costs[start] = 0.0
    expanded = 0
    while True:
        open_costs = np.where(closed, np.inf, costs) + h
        cell = np.unravel_index(open_costs.argmin(), open_costs.shape)
        if open_costs[cell] == np.inf:
            break
        closed[cell] = True
        expanded += 1
        if tuple(int(c) for c in cell) == tuple(goal):
            break
        mod.update_step(cell, costs, predecessors, occ)
    return expanded, costs[tuple(goal)]


@pytest.fixture(scope="module")
def maps():
    out = []
    for seed in range(6):
        occ = helpers.synthetic_map(seed, shape=(30, 30), n_boxes=6, unknown_patches=1)
        start, goal = helpers.random_start_goal(occ, np.random.default_rng(seed), min_distance=12)
        out.append((occ, start, goal))
    return out


# ------------------------------------------------------------------------- helpers (no task, always run)


def test_helpers_synthetic_maps_and_start_goal():
    occ = helpers.synthetic_map(1)
    assert occ.shape == (60, 60) and occ.min() >= 0.0 and occ.max() <= 1.0
    start, goal = helpers.random_start_goal(occ, np.random.default_rng(1))
    assert occ[start] < 0.5 and occ[goal] < 0.5 and math.dist(start, goal) >= 20


def test_helpers_navigation_function_is_a_path_length():
    world = helpers.make_grid_world([], (4.0, 2.0), goal=(3.5, 1.0), robot_radius=0.25)
    assert world.value(np.array([[3.5, 1.0]]))[0] == pytest.approx(0.0, abs=0.05)
    assert world.value(np.array([[1.5, 1.0]]))[0] == pytest.approx(2.0, abs=0.05)
    assert world.gradient(np.array([[2.0, 1.0]]))[0, 0] < 0           # the value falls towards the goal


# ---------------------------------------------------------------------------------- Ex 1 (a), (b), (c)


def test_ex1a_interior_cell_has_eight_neighbours(mod):
    cells = mod.get_neighborhood((5, 5), (10, 10))
    assert len(cells) == 8 and len(set(cells)) == 8 and (5, 5) not in cells
    assert all(max(abs(x - 5), abs(y - 5)) == 1 for x, y in cells)


@pytest.mark.parametrize("cell, count", [((0, 0), 3), ((9, 9), 3), ((0, 5), 5), ((9, 4), 5), ((4, 0), 5)])
def test_ex1a_border_cells(mod, cell, count):
    cells = mod.get_neighborhood(cell, (10, 10))
    assert len(cells) == count
    assert all(0 <= x < 10 and 0 <= y < 10 for x, y in cells)


def test_ex1b_edge_cost_values(mod):
    occ = np.zeros((3, 3))
    occ[1, 2], occ[2, 2], occ[2, 1] = 0.2, 0.5, 0.49
    assert mod.get_edge_cost((0, 0), (0, 1), occ) == pytest.approx(1.0)
    assert mod.get_edge_cost((0, 0), (1, 1), occ) == pytest.approx(math.sqrt(2.0))
    assert mod.get_edge_cost((0, 2), (1, 2), occ) == pytest.approx(1.0 + 10 * 0.2)
    assert mod.get_edge_cost((1, 1), (2, 2), occ) == math.inf            # occupancy 0.5: an obstacle
    assert mod.get_edge_cost((1, 1), (2, 1), occ) == pytest.approx(1.0 + 4.9)
    assert mod.get_edge_cost((1, 1), (2, 1), occ, threshold=0.3) == math.inf
    assert mod.get_edge_cost((0, 2), (1, 2), occ, weight=0.0) == pytest.approx(1.0)


def test_ex1c_update_step_relaxes_only_cheaper_cells(mod):
    occ = np.zeros((3, 3))
    occ[0, 0] = 0.9                                                     # an obstacle
    costs = np.full((3, 3), np.inf)
    costs[1, 1], costs[2, 2] = 5.0, 5.5
    predecessors = -np.ones((3, 3, 2), int)
    changed = mod.update_step((1, 1), costs, predecessors, occ)
    assert set(map(tuple, changed)) == {(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)}
    assert costs[0, 1] == pytest.approx(6.0) and costs[0, 2] == pytest.approx(5.0 + math.sqrt(2))
    assert costs[2, 2] == 5.5 and costs[0, 0] == np.inf                 # no update: not cheaper, obstacle
    np.testing.assert_array_equal(predecessors[0, 1], [1, 1])
    np.testing.assert_array_equal(predecessors[2, 2], [-1, -1])


def test_ex1c_dijkstra_matches_scipy(mod, maps):
    for occ, start, goal in maps:
        reference = scipy_costs_from(occ, start)
        result = mod.plan_path(occ, start, goal, heuristic_factor=0.0)
        assert result.found and result.path[0] == start and result.path[-1] == goal
        assert result.g_goal == pytest.approx(reference[goal], rel=1e-12)
        closed = result.closed
        np.testing.assert_allclose(result.costs[closed], reference[closed], rtol=1e-12)


# ---------------------------------------------------------------------------------------- Ex 2 (b), (c)


def test_ex2b_heuristic_is_admissible_and_consistent(mod, maps):
    for occ, _, goal in maps:
        to_goal = helpers.cost_to_go(occ, goal, reference_edge_cost, mod.get_neighborhood)
        finite = np.isfinite(to_goal)
        for x, y in np.argwhere(finite):
            h = mod.get_heuristic((x, y), goal)
            assert h <= to_goal[x, y] + 1e-9                             # admissible: h <= h*
            for n in mod.get_neighborhood((x, y), occ.shape):
                c = reference_edge_cost((x, y), n, occ)
                if math.isfinite(c):
                    assert h <= c + mod.get_heuristic(n, goal) + 1e-9   # consistent
        assert mod.get_heuristic(goal, goal) == 0.0


def test_ex2b_astar_is_optimal_and_expands_fewer_cells(mod, maps):
    for occ, start, goal in maps:
        dijkstra_result = mod.plan_path(occ, start, goal, heuristic_factor=0.0)
        astar = mod.plan_path(occ, start, goal, heuristic_factor=1.0)
        assert astar.g_goal == pytest.approx(dijkstra_result.g_goal, rel=1e-12)
        assert astar.expanded <= dijkstra_result.expanded


@pytest.mark.parametrize("factor", [1.5, 2.0, 5.0, 10.0])
def test_ex2c_weighted_astar_cost_bound(mod, maps, factor):
    for occ, start, goal in maps:
        optimum = mod.plan_path(occ, start, goal, heuristic_factor=1.0).g_goal
        result = mod.plan_path(occ, start, goal, heuristic_factor=factor)
        cost = helpers.path_cost(result.path, occ, reference_edge_cost)
        assert optimum - 1e-9 <= cost <= result.g_goal + 1e-9 <= factor * optimum + 1e-9


def test_ex2c_heap_search_expands_like_the_framework_loop(mod, maps):
    for occ, start, goal in maps[:3]:
        for factor in (0.0, 1.0, 2.0, 5.0, 10.0):
            result = mod.plan_path(occ, start, goal, heuristic_factor=factor)
            expanded, g_goal = argmin_search(mod, occ, start, goal, factor)
            assert (result.expanded, result.g_goal) == (expanded, g_goal)


# ---------------------------------------------------------------------------------------- convolution


def test_conv_deck_1d_example(mod):
    """Deck 19-pathplanning p44: cells c0..c5, two runs. Our exact values from the p45 rule."""
    out = mod.convolve_map(np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), runs=2)
    np.testing.assert_allclose(out, [11 / 12, 11 / 16, 5 / 16, 1 / 16, 0.0, 0.0], atol=1e-15)


def test_conv_opens_a_thin_wall(mod):
    """A wall of one cell between free cells: 0.5 after one run, 0.375 after two runs, below the threshold 0.5."""
    wall = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    assert mod.convolve_map(wall, runs=1)[2] == pytest.approx(0.5)
    assert mod.convolve_map(wall, runs=2)[2] == pytest.approx(0.375)


def test_conv_2d_rows_and_columns(mod):
    rng = np.random.default_rng(0)
    occ = rng.uniform(size=(7, 5))

    def K(n):
        k = np.zeros((n, n))
        for i in range(1, n - 1):
            k[i, i - 1:i + 2] = (0.25, 0.5, 0.25)
        k[0, :2], k[-1, -2:] = (2 / 3, 1 / 3), (1 / 3, 2 / 3)
        return k

    before = occ.copy()
    np.testing.assert_allclose(mod.convolve_map(occ, runs=1), K(7) @ occ @ K(5).T, atol=1e-14)
    np.testing.assert_allclose(mod.convolve_map(occ, runs=3), np.linalg.matrix_power(K(7), 3) @ occ
                               @ np.linalg.matrix_power(K(5), 3).T, atol=1e-14)
    np.testing.assert_array_equal(occ, before)                          # the input stays unchanged
    np.testing.assert_allclose(mod.convolve_map(np.full((4, 4), 0.3), runs=2), 0.3, atol=1e-15)


# ------------------------------------------------------------------------------------------------ DWA


def test_dwa_dynamic_window(mod):
    p = helpers.RobotParams()
    lo_v, hi_v, lo_w, hi_w = mod.dynamic_window(0.0, 0.0, p)
    assert (lo_v, lo_w) == (0.0, pytest.approx(-p.a_omega * p.dt))
    assert hi_v == pytest.approx(p.a_v * p.dt) and hi_w == pytest.approx(p.a_omega * p.dt)
    window = mod.dynamic_window(p.v_max, p.omega_max, p)
    assert window == pytest.approx((p.v_max - p.a_v * p.dt, p.v_max, p.omega_max - p.a_omega * p.dt, p.omega_max))


def test_dwa_admissible(mod):
    p = helpers.RobotParams()
    assert mod.admissible(1.0, 0.5, math.inf, p) and mod.admissible(0.0, 1.0, 0.0, p)
    d = 0.36
    v_stop = math.sqrt(2 * d * p.a_v)                                   # 0.6 m/s stops within 0.36 m
    assert mod.admissible(v_stop - 1e-9, 0.0, d, p) and not mod.admissible(v_stop + 1e-6, 0.0, d, p)
    slow_turn = dataclasses.replace(p, a_omega=0.5)                     # turn angle left: d |w| / v
    assert mod.admissible(0.5, 0.4, 0.26, slow_turn) and not mod.admissible(0.5, 1.0, 0.26, slow_turn)


def test_dwa_navigation_terms(mod):
    p = helpers.RobotParams()
    world = helpers.make_grid_world([], (4.0, 2.0), goal=(3.5, 1.0), robot_radius=0.25)
    east = mod.nf_terms(0.5, (1.5, 1.0, 0.0), (1.0, 1.0), world, world.goal, p)
    west = mod.nf_terms(0.5, (0.5, 1.0, math.pi), (1.0, 1.0), world, world.goal, p)
    assert east[0] == pytest.approx(0.5) and east[1] == pytest.approx(1.0, abs=0.05) and east[2] > 0.4 and east[3] == 0
    assert west[1] == pytest.approx(-1.0, abs=0.05) and west[2] < -0.4
    assert mod.nf_terms(0.2, (3.4, 1.1, 0.0), (3.0, 1.0), world, world.goal, p)[3] == 1.0


def test_dwa_reaches_the_goal_in_an_open_room(mod):
    p = helpers.RobotParams()
    world = helpers.make_grid_world([(1.6, 0.0, 2.0, 1.0)], (4.0, 2.0), goal=(3.5, 0.6), robot_radius=0.25)
    run = helpers.simulate_dwa(world, (0.5, 0.6, 0.0), p, (0.6, 0.5, 1.0, 1.0), mod.dynamic_window,
                               mod.admissible, mod.nf_terms, max_time=20.0)
    assert run["outcome"] == "goal" and run["min_clearance"] > p.radius


# ------------------------------------------------------------------------------- private course copy


@pytest.mark.private
def test_course_map_inflation_facts(mod):
    occ = helpers.load_course_map()
    assert occ.shape == (53, 49)
    start, goal = helpers.COURSE_START, helpers.COURSE_GOAL
    costs = {f: mod.plan_path(occ, start, goal, heuristic_factor=f) for f in (0.0, 1.0, 2.0, 5.0, 10.0)}
    optimum = costs[0.0].g_goal
    assert costs[1.0].g_goal == pytest.approx(optimum, rel=1e-12)
    assert costs[1.0].expanded < costs[0.0].expanded
    for factor in (2.0, 5.0, 10.0):
        cost = helpers.path_cost(costs[factor].path, occ, reference_edge_cost)
        assert optimum < cost <= factor * optimum                       # not optimal, but within the bound


@pytest.mark.private
def test_course_map_heap_matches_the_framework_loop(mod):
    occ = helpers.load_course_map()
    for factor in (0.0, 1.0, 2.0, 5.0, 10.0):
        result = mod.plan_path(occ, helpers.COURSE_START, helpers.COURSE_GOAL, heuristic_factor=factor)
        assert (result.expanded, result.g_goal) == argmin_search(mod, occ, helpers.COURSE_START, helpers.COURSE_GOAL,
                                                                 factor)
