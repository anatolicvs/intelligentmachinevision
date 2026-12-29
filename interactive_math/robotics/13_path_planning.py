# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np


@app.function
def priority(g, h, eps):
    """The key f(n) = g(n) + eps h(n) that orders the open cells.

    eps = 0: Dijkstra (1959). eps = 1: A* (Hart, Nilsson and Raphael 1968).
    eps > 1: weighted A* (Pohl 1970, "Heuristic search viewed as path finding in a graph", Artificial Intelligence 1).
    """
    return g + eps * h


@app.function
def cost_bound(eps, c_star):
    """The largest path cost that the search may return with a consistent h and eps >= 0: max(eps, 1) c*.

    For eps > 1, Likhachev, Gordon and Thrun (ARA*, NIPS 2003) cite Pearl, Heuristics (1984).
    Their Theorem 1 gives the bound for a search that never expands a closed cell again.
    ARA* also lowers g of a closed cell, but that change reaches no open cell. So the bound holds for best_first too.
    """
    return max(eps, 1.0) * c_star


@app.function
def grid_graph(free, mud, w):
    """The 8-connected grid as an adjacency list of (cell, cost) pairs. Cell (x, y) has the number y * width + x.

    A step p -> q into a free cell q costs ||q - p|| + w mud(q): 1 or sqrt(2), plus w if q is mud.
    Sheet 11 uses the same step cost with the occupancy probability in place of mud (README, Ex 1 (b)).
    As in sheet 11, a diagonal step may pass the corner of a blocked cell.
    """
    rows, cols = free.shape
    adj = [[] for _ in range(rows * cols)]
    for y in range(rows):
        for x in range(cols):
            if not free[y, x]:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    qx, qy = x + dx, y + dy
                    if (dx or dy) and 0 <= qx < cols and 0 <= qy < rows and free[qy, qx]:
                        adj[y * cols + x].append((qy * cols + qx, math.hypot(dx, dy) + w * float(mud[qy, qx])))
    return adj


@app.function
def straight_line(shape, goal):
    """The heuristic h(n) = ||n - goal||, the straight-line distance in cells, for every cell of a (rows, cols) grid."""
    rows, cols = shape
    y, x = np.divmod(np.arange(rows * cols), cols)
    return np.hypot(x - goal % cols, y - goal // cols)


@app.function
def best_first(adj, h, start, goal, eps):
    """Dijkstra (eps = 0), A* (eps = 1) or weighted A* (eps > 1) on a graph with step costs >= 0.

    Each step closes the open cell with the smallest f = g + eps h (on a tie: the smallest cell number).
    Then it lowers g of each neighbor n' that is not closed, if g(n) + c(n, n') < g(n').
    Sheet 11, Ex 1 (c), has the same test and runs it for closed cells too.
    A closed cell never opens again, as in sheet 11.
    Returns the cost g(goal) (inf: no path), the path, the closed cells in their order, and g of every cell.
    """
    n = len(adj)
    g = [math.inf] * n
    parent = [-1] * n
    closed = [False] * n
    f_open = np.full(n, np.inf)  # the key of each open cell; inf for all other cells
    g[start] = 0.0
    f_open[start] = priority(0.0, h[start], eps)
    order = []
    while True:
        u = int(np.argmin(f_open))
        if f_open[u] == np.inf:  # no open cell is left: no path
            break
        f_open[u] = np.inf
        closed[u] = True
        order.append(u)
        if u == goal:
            break
        for v, c in adj[u]:
            if not closed[v] and g[u] + c < g[v]:
                g[v] = g[u] + c
                parent[v] = u
                f_open[v] = priority(g[v], h[v], eps)
    path = []
    if closed[goal]:
        v = goal
        while v != -1:
            path.append(v)
            v = parent[v]
    return {"cost": g[goal] if closed[goal] else math.inf, "path": path[::-1], "closed": order, "g": np.array(g)}


@app.function
def wall_layout():
    """Section 1 map: 31 x 21 cells, start (3, 10), goal at x = 27, and a wall at x = 15 around y = 10."""
    return {"cols": 31, "rows": 21, "start": (3, 10), "goal_x": 27, "wall_x": 15, "mid": 10}


@app.function
def wall_map(goal_y, half):
    """Section 1 grid: (free cells, mud cells, start, goal). The wall covers y = 10 - half ... 10 + half: 2 half + 1 cells."""
    lay = wall_layout()
    half = int(round(half))
    free = np.ones((lay["rows"], lay["cols"]), bool)
    free[lay["mid"] - half: lay["mid"] + half + 1, lay["wall_x"]] = False
    start = lay["start"][1] * lay["cols"] + lay["start"][0]
    return free, np.zeros_like(free), start, int(round(goal_y)) * lay["cols"] + lay["goal_x"]


@app.function
def swamp_layout():
    """Section 2 map: 31 x 17 cells, start (2, 8), goal (28, 8), mud for x = 10 ... 20 and y = 3 ... 13."""
    return {"cols": 31, "rows": 17, "start": (2, 8), "goal": (28, 8), "mud_x": (10, 20), "mud_y": (3, 13)}


@app.function
def swamp_map():
    """Section 2 grid: (free cells, mud cells, start, goal). All cells are free; the mud only costs more."""
    lay = swamp_layout()
    free = np.ones((lay["rows"], lay["cols"]), bool)
    mud = np.zeros_like(free)
    mud[lay["mud_y"][0]: lay["mud_y"][1] + 1, lay["mud_x"][0]: lay["mud_x"][1] + 1] = True
    (sx, sy), (gx, gy) = lay["start"], lay["goal"]
    return free, mud, sy * lay["cols"] + sx, gy * lay["cols"] + gx


@app.function
def mud_crossing_cost(w):
    """Section 2: the cost of the straight path from the start to the goal along their row.

    Each of its gx - sx steps costs 1, plus w for each step into one of the mud cells of that row.
    """
    lay = swamp_layout()
    (sx, sy), (gx, _) = lay["start"], lay["goal"]
    in_rows = lay["mud_y"][0] <= sy <= lay["mud_y"][1]
    return (gx - sx) + w * (lay["mud_x"][1] - lay["mud_x"][0] + 1 if in_rows else 0)


@app.function
def ratio_sweep(adj, h, start, goal, eps_values):
    """c(path) / c* of the search for each eps in eps_values, and c*. A* (eps = 1) gives c* for a consistent h."""
    c_star = best_first(adj, h, start, goal, 1.0)["cost"]
    return np.array([best_first(adj, h, start, goal, e)["cost"] / c_star for e in eps_values]), c_star


@app.function
def two_roads_costs():
    """Section 3: the costs of the two steps of the cheap road, s -> a and a -> t."""
    return 1.0, 9.0


@app.function
def two_roads(c_b, costs=None):
    """Section 3 graph: s = 0, a = 1, t = 2. Roads s-a and a-t (costs, default two_roads_costs()) and the direct road s-t (c_b).

    h = (sa + at, at, 0) is the exact cost to t when c_b >= sa + at, so h is admissible and consistent.
    Returns (adjacency list, h).
    """
    sa, at = two_roads_costs() if costs is None else costs
    adj = [[(1, sa), (2, c_b)], [(0, sa), (2, at)], [(0, c_b), (1, at)]]
    return adj, np.array([sa + at, at, 0.0])


@app.function
def two_roads_threshold(eps, costs=None):
    """The search takes the direct road if c_b < f(a) = g(a) + eps h(a) = sa + eps at (closed form)."""
    sa, at = two_roads_costs() if costs is None else costs
    return priority(sa, at, eps)


@app.function
def two_roads_slider():
    """Section 3 slider of c_B: (min, max, step). The minimum lies one step above the cheap road, sa + at.

    At eps = 1 and c_B = sa + at the keys of a and t tie, and both roads cost the same. The update needs a
    strictly lower cost, so t keeps the parent s and the search returns the direct road. The slider leaves this tie out.
    """
    step = 0.5
    return sum(two_roads_costs()) + step, 50.0, step


@app.function
def two_roads_sweep(eps, c_values):
    """For each direct-road cost in c_values: the ratio c(path) / c* of the search, and True if it takes the direct road."""
    c_cheap = sum(two_roads_costs())
    ratios, direct = [], []
    for c_b in c_values:
        adj, h = two_roads(c_b)
        run = best_first(adj, h, 0, 2, eps)
        ratios.append(run["cost"] / min(c_b, c_cheap))
        direct.append(run["path"] == [0, 2])
    return np.array(ratios), np.array(direct)


@app.function
def bellman_ford(adj, source, reverse=False):
    """Independent check: Bellman-Ford (Bellman 1958, Ford 1956) in min-plus matrix form.

    Returns the cheapest cost from `source` to every cell.
    reverse=True gives the cheapest cost from every cell to `source`: h* when `source` is the goal.
    """
    n = len(adj)
    w = np.full((n, n), np.inf)
    for u, steps in enumerate(adj):
        for v, c in steps:
            w[u, v] = c
    if reverse:
        w = w.T
    d = np.full(n, np.inf)
    d[source] = 0.0
    for _ in range(n):
        new = np.minimum(d, np.min(d[:, None] + w, axis=0))
        if np.array_equal(new, d):
            break
        d = new
    return d


@app.function
def random_map(seed, rows=9, cols=13):
    """A seeded test map: about 20 % blocked cells and 35 % mud. The corners (0, 0) and (cols - 1, rows - 1) are free."""
    rng = np.random.default_rng(seed)
    free = rng.random((rows, cols)) >= 0.2
    mud = rng.random((rows, cols)) < 0.35
    free[0, 0] = free[-1, -1] = True
    return free, mud


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What do g(n), h(n) and the weight eps mean in f(n) = g(n) + eps h(n)?",
         "g(n): cost of the best path found from the start to n. h(n): estimate of the cost from n to the goal. eps: the weight on h."),
        ("Which weights give Dijkstra, A* and weighted A*?",
         "Dijkstra uses eps = 0, A* uses eps = 1 and weighted A* uses eps > 1. "
         "With a consistent h, every 0 <= eps <= 1 returns the cheapest path."),
        ("What does weighted A* promise about the cost of its path?",
         "With a consistent h: c(path) <= eps c*. It often closes fewer cells and loses at most the factor eps."),
        ("Why is the straight-line distance admissible on a grid with mud?",
         "Each step costs its length plus a mud term >= 0. No path to the goal is shorter than the straight line."),
        ("Is the bound c(path) <= eps c* tight?",
         "Yes. Two roads: a cheap road with most of its cost still ahead, and an expensive direct road. "
         "The search takes the direct road up to a cost of almost eps c*."),
        ("Your search never opens a closed cell again. What condition on h guarantees that A* stays optimal?",
         "Consistency: h(n) <= c(n, n') + h(n') for each step, and h(goal) = 0. Admissibility alone is not enough."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Straight line is the shortest path",
         "No path between two points is shorter than the straight line between them."),
        ("T2", "Path cost sums its step costs",
         "The cost of a path is the sum of the costs of its steps."),
        ("T3", "Step costs its length plus mud",
         r"A step into a free cell costs its length, 1 or $\sqrt 2$, plus $w \ge 0$ if the cell is mud."),
        ("T4", "Search closes the smallest key",
         r"Each step of the search closes the open cell with the smallest key $f = g + \varepsilon\, h$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("H", "Straight line never overestimates", ["T1", "T2", "T3"]),
        ("O", "Weights up to 1 find cheapest", ["H", "T4"]),
        ("B", "Cost at most weight times cheapest", ["H", "T4"]),
        ("G", "Two roads make the bound tight", ["B", "O"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A robot steps from cell (0, 0) to the diagonal cell (1, 1). How long is the step?",
         "√2, about 1.41", ["1, like a straight step", "2, one step in x and one in y"],
         r"Pythagoras: the step moves 1 in $x$ and 1 in $y$, so its length is $\sqrt{1^2 + 1^2} = \sqrt 2 \approx 1.41$. "
         "The answer 2 adds the two moves along the axes: that is the detour over (1, 0). "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "A path runs from (0, 0) over (4, 0) to (4, 3). How long is the path, "
                    "and how long is the straight line from (0, 0) to (4, 3)?",
         "7 and 5", ["7 and 7", "5 and 5", "5 and 7"],
         r"The path has the legs 4 and 3, so it is 7 long. The straight line is $\sqrt{4^2 + 3^2} = 5$. "
         "No path between two points is shorter than the straight line (T1). "
         "The answer 7 and 7 measures the straight line along the axes, as on a city map. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "An occupancy grid stores p = 0.9 for a cell. What does 0.9 say?",
         "The chance that an obstacle fills the cell",
         ["The share of the cell that an obstacle covers", "The share of beams that ended in the cell"],
         "Each cell of an occupancy grid holds one probability: the chance that an obstacle fills the cell. "
         "The map treats each cell as full or free, so the answer about cover mixes a probability with an area. "
         "Sheet 11 adds 10 times this chance to the step cost, as the mud of section 2 does. "
         "If this was new, read [Occupancy grid mapping](09_occupancy_grid.py), section 1."),
        (1, "Two cells are open: n with g = 4 and h = 10, m with g = 8 and h = 5. "
            "Which one closes first at ε = 0, and which at ε = 1?",
         "n at ε = 0, m at ε = 1", ["n at both weights", "m at both weights", "m at ε = 0, n at ε = 1"],
         r"At $\varepsilon = 0$ the keys are $f(n) = 4$ and $f(m) = 8$, so $n$ closes first. "
         r"At $\varepsilon = 1$ they are $f(n) = 4 + 10 = 14$ and $f(m) = 8 + 5 = 13$, so $m$ closes first (T4). "
         r"The answer n at both weights forgets that $\varepsilon$ weighs the cost still ahead."),
        (1, "On the start map you raise ε from 0 to 1. What happens to the cost of the path?",
         "It stays the same", ["It rises with ε", "It falls with ε"],
         r"With a consistent $h$, every weight from 0 to 1 returns the cheapest path (first derivation). "
         "On the start map the path costs 29.80 for each of these weights. Only the work changes: "
         "Dijkstra closes 601 cells and A* closes 286. "
         r"A falling cost would mean that A* finds a cheaper path than Dijkstra, but both return $c^*$."),
        (2, "A planner runs weighted A* with ε = 2 and the straight-line h. The cheapest path costs 25. "
            "Which path cost can it return?",
         "Any cost from 25 to 50", ["Only 25, the cheapest cost", "Any cost from 12.5 to 25", "Any cost above 25"],
         r"No path costs less than $c^* = 25$, and the bound caps the cost at $\varepsilon\, c^* = 2 \cdot 25 = 50$. "
         r"The cost 25 alone is the promise of weights up to 1 (section 1). A weight above 1 trades cost for fewer closed cells."),
        (2, "You raise the mud cost w. Does the straight-line h still never overestimate the cost to the goal?",
         "Yes, for every w ≥ 0", ["Only while w stays below 1", "No, it overestimates in the mud"],
         r"Each step costs at least its length (T3). A path costs the sum of its steps (T2), so at least its length. "
         r"That length is at least the straight line (T1). Mud raises the true cost, so $h$ falls further below it. "
         r"The claim that mud makes $h$ overestimate swaps the two sides of the inequality."),
        (3, "Take the two roads with ε = 4. Below which cost $c_{B}$ of the direct road does the search take the direct road?",
         "37", ["40", "13", "10"],
         r"After $s$ closes, $f(a) = 1 + 4 \cdot 9 = 37$ and $f(t) = c_B$. The search closes $t$ first when $c_B < 37$ (T4). "
         r"The answer 40 is the bound $\varepsilon\, c^*$: it caps the ratio, but the edge sits lower, at $f(a)$. "
         r"The answer 13 puts the weight on the first step instead of on the cost ahead. The answer 10 is $c^*$."),
        (3, "The road over a costs 10 in two steps. Which split makes the search lose the most at ε = 2?",
         "A cheap first step and a costly second step",
         ["A costly first step and a cheap second step", "Two steps of equal cost"],
         r"The direct road wins while $c_B < f(a) = c(s, a) + \varepsilon\, c(a, t)$. "
         r"Only the cost ahead of $a$ gets the weight $\varepsilon$. "
         r"At $\varepsilon = 2$ the split 1 + 9 lets the ratio come up to 1.9. The split 5 + 5 gives 1.5, and 9 + 1 gives 1.1. "
         r"A costly first step lies behind $a$, where $\varepsilon$ does not weigh it."),
    ]


@app.function
def quiz_options(card):
    """The options of a quiz card in a fixed mixed order: the right answer is not always first."""
    _, question, right, wrongs, _ = card
    options = [right, *wrongs]
    order = np.random.default_rng(sum(map(ord, question))).permutation(len(options))
    return [options[i] for i in order]


@app.function
def quiz_group(where):
    """(numbered question, options) for the quiz cards of `where`, in order."""
    cards = [c for c in quiz_cards() if c[0] == where]
    return [(f"{k}. {c[1]}", quiz_options(c)) for k, c in enumerate(cards, start=1)]


@app.function
def quiz_feedback(where, values):
    """(title, text) for each quiz question of `where`, given the chosen options (None: no answer yet)."""
    cards = [c for c in quiz_cards() if c[0] == where]
    out = []
    for k, (card, value) in enumerate(zip(cards, values), start=1):
        right, why = card[2], card[4]
        if value is None:
            out.append((f"Question {k}: answer first, then open", f"The answer: {right}. {why}"))
        elif value == right:
            out.append((f"Question {k}: right", why))
        else:
            out.append((f"Question {k}: not this one", f"The answer: {right}. {why}"))
    return out


@app.function
def map_mermaid():
    """The dependency map as Mermaid code: the given truths on top, the goal at the bottom."""
    lines = ["graph TD"]
    lines += [f'    {tid}(["{tid}: {label}"])' for tid, label, _ in given_truths()]
    for nid, label, parents in idea_map():
        lines.append(f'    {nid}["{label}"]')
        lines += [f"    {p} --> {nid}" for p in parents]
    return "\n".join(lines)


@app.function
def test_grid_graph_counts_the_8_neighborhood():
    # Closed form for an all-free r x c grid: r(c-1) + c(r-1) straight and 2(r-1)(c-1) diagonal neighbor pairs.
    for rows, cols in [(1, 5), (4, 4), (5, 7), (21, 31)]:
        adj = grid_graph(np.ones((rows, cols), bool), np.zeros((rows, cols), bool), 0.0)
        costs = [c for steps in adj for _, c in steps]
        straight, diagonal = rows * (cols - 1) + cols * (rows - 1), 2 * (rows - 1) * (cols - 1)
        assert len(costs) == 2 * (straight + diagonal)
        assert abs(sum(costs) - 2 * (straight + math.sqrt(2.0) * diagonal)) < 1e-9
    # A step into a mud cell costs its length plus w; a step out of it costs its length only.
    mud = np.zeros((2, 2), bool)
    mud[1, 1] = True
    adj = grid_graph(np.ones((2, 2), bool), mud, 5.0)
    assert abs(dict(adj[0])[3] - (math.sqrt(2.0) + 5.0)) < 1e-12
    assert abs(dict(adj[3])[0] - math.sqrt(2.0)) < 1e-12
    # Section 2: the steps of the straight path along the start row add up to mud_crossing_cost (closed form).
    free, mud, start, goal = swamp_map()
    for w in (0.0, 2.0, 6.0):
        adj = grid_graph(free, mud, w)
        row = list(range(start, goal + 1))
        assert abs(sum(dict(adj[p])[q] for p, q in zip(row, row[1:])) - mud_crossing_cost(w)) < 1e-9


@app.function
def test_dijkstra_g_equals_bellman_ford():
    # Seeded maps: the inputs are fixed and the claim is a theorem, so a failure means a bug, never chance.
    # Sums of fewer than 120 steps of length 1, sqrt(2) and w: the float error stays far below 1e-9.
    for seed in range(8):
        free, mud = random_map(seed)
        adj = grid_graph(free, mud, 3.0)
        goal = free.size - 1
        run = best_first(adj, straight_line(free.shape, goal), 0, goal, 0.0)
        ref = bellman_ford(adj, 0)
        for cell in run["closed"]:
            assert abs(run["g"][cell] - ref[cell]) < 1e-9
        assert run["cost"] == ref[goal] or abs(run["cost"] - ref[goal]) < 1e-9
    # Dijkstra closes every cell that costs less than c* to reach before the goal. Seeded maps and the section 1 map.
    cases = [(*random_map(seed), 0, None) for seed in range(8)] + [wall_map(10, 6)]
    for free, mud, start, goal in cases:
        goal = free.size - 1 if goal is None else goal
        adj = grid_graph(free, mud, 3.0)
        run = best_first(adj, straight_line(free.shape, goal), start, goal, 0.0)
        ref = bellman_ford(adj, start)
        closed = set(run["closed"])
        assert all(int(cell) in closed for cell in np.flatnonzero(ref < ref[goal] - 1e-9))


@app.function
def test_small_weights_return_the_optimum():
    # For 0 <= eps <= 1 the key eps h is consistent, so the search returns c*. Bellman-Ford gives c* on its own.
    for seed in range(8):
        free, mud = random_map(seed + 100)
        adj = grid_graph(free, mud, 2.0)
        goal = free.size - 1
        h = straight_line(free.shape, goal)
        c_star = bellman_ford(adj, 0)[goal]
        for eps in (0.25, 0.5, 1.0):
            cost = best_first(adj, h, 0, goal, eps)["cost"]
            assert cost == c_star or abs(cost - c_star) < 1e-9


@app.function
def test_weighted_search_keeps_the_bound():
    # Seeded maps, three mud costs, four weights. Bellman-Ford gives c*. The path must be a chain of real steps.
    checked = 0
    for seed in range(30):
        free, mud = random_map(seed + 200)
        goal = free.size - 1
        h = straight_line(free.shape, goal)
        for w in (0.0, 2.0, 10.0):
            adj = grid_graph(free, mud, w)
            c_star = bellman_ford(adj, 0)[goal]
            for eps in (1.5, 2.0, 3.0, 5.0):
                run = best_first(adj, h, 0, goal, eps)
                if not math.isfinite(c_star):
                    assert run["cost"] == math.inf and run["path"] == []
                    continue
                steps = [dict(adj[p])[q] for p, q in zip(run["path"], run["path"][1:])]
                assert run["path"][0] == 0 and run["path"][-1] == goal
                assert abs(sum(steps) - run["cost"]) < 1e-9
                assert run["cost"] <= cost_bound(eps, c_star) + 1e-9
                checked += 1
    assert checked >= 200


@app.function
def test_straight_line_is_admissible_and_consistent():
    # h* from Bellman-Ford on the reversed steps; the consistency check runs over every step of every map.
    for seed in range(8):
        free, mud = random_map(seed + 300)
        adj = grid_graph(free, mud, 4.0)
        goal = free.size - 1
        h = straight_line(free.shape, goal)
        h_star = bellman_ford(adj, goal, reverse=True)
        assert h[goal] == 0.0
        assert np.all(h <= h_star + 1e-9)
        for p, steps in enumerate(adj):
            for q, c in steps:
                assert h[p] <= c + h[q] + 1e-9


@app.function
def test_two_roads_reach_the_bound():
    # Brute force: list every simple path of the small graph. The cheapest one gives c*, and h* for each node.
    # Each cost is a sum of at most 3 numbers, so the float error stays near 1e-14; the tolerances leave a wide margin.
    def simple_paths(adj, s, t):
        found, stack = [], [(s, [s], 0.0)]
        while stack:
            u, path, cost = stack.pop()
            if u == t:
                found.append(cost)
                continue
            for v, c in adj[u]:
                if v not in path:
                    stack.append((v, path + [v], cost + c))
        return found

    c_min, c_max, _ = two_roads_slider()
    for eps in (1.0, 1.5, 2.0, 3.0, 5.0):
        edge = two_roads_threshold(eps)
        for c_b in (edge - 1e-6, edge, edge + 1e-6, c_min, 30.0, c_max):
            if not c_min <= c_b <= c_max:  # only the slider range of c_B
                continue
            adj, h = two_roads(c_b)
            c_star = min(simple_paths(adj, 0, 2))
            for node in range(3):
                assert h[node] <= min(simple_paths(adj, node, 2)) + 1e-12
            assert all(h[p] <= c + h[q] + 1e-12 for p in range(3) for q, c in adj[p])
            run = best_first(adj, h, 0, 2, eps)
            assert (run["path"] == [0, 2]) == (c_b < edge)
            assert abs(run["cost"] - (c_b if c_b < edge else c_star)) < 1e-9
            assert run["cost"] <= cost_bound(eps, c_star) + 1e-9
    # Below the slider: at eps = 1 and c_b = 10 the keys tie, and both roads cost 10.
    # a closes first, but the update needs a strictly lower cost, so t keeps the parent s.
    run = best_first(*two_roads(10.0), 0, 2, 1.0)
    assert run["closed"] == [0, 1, 2] and run["path"] == [0, 2] and abs(run["cost"] - 10.0) < 1e-12
    # Derivation: with the step costs delta and c* - delta, the ratio just below the edge is eps - delta (eps - 1) / c*.
    for eps in (1.5, 2.0, 5.0):
        for delta in (1.0, 0.1, 0.01):
            costs = (delta, 10.0 - delta)
            run = best_first(*two_roads(two_roads_threshold(eps, costs) - 1e-6, costs), 0, 2, eps)
            assert run["path"] == [0, 2]
            assert abs(run["cost"] / 10.0 - (eps - delta * (eps - 1.0) / 10.0)) < 1e-6


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). No random numbers: no false failure.
    # Footing: a diagonal step costs sqrt(2) = 1.41; the path over (4, 0) to (4, 3) is 7 long, the straight line 5,
    # and the cheapest grid path (3 diagonal steps and 1 straight step) is not shorter than the straight line.
    diagonal = dict(grid_graph(np.ones((2, 2), bool), np.zeros((2, 2), bool), 0.0)[0])[3]
    assert abs(diagonal - math.sqrt(2.0)) < 1e-12 and round(diagonal, 2) == 1.41
    free, mud = np.ones((4, 5), bool), np.zeros((4, 5), bool)
    adj, goal = grid_graph(free, mud, 0.0), 3 * 5 + 4
    path = [0, 1, 2, 3, 4, 9, 14, 19]
    assert abs(sum(dict(adj[p])[q] for p, q in zip(path, path[1:])) - 7.0) < 1e-12
    assert abs(straight_line(free.shape, goal)[0] - 5.0) < 1e-12
    assert 5.0 <= bellman_ford(adj, 0)[goal] <= 7.0
    # Section 1: the keys 4 and 8 at eps = 0, 14 and 13 at eps = 1. On the start map every eps from 0 to 1
    # returns the cost 29.80; Dijkstra closes 601 cells and A* 286.
    assert (priority(4.0, 10.0, 0.0), priority(8.0, 5.0, 0.0)) == (4.0, 8.0)
    assert (priority(4.0, 10.0, 1.0), priority(8.0, 5.0, 1.0)) == (14.0, 13.0)
    free, mud, start, goal = wall_map(10, 6)
    adj, h = grid_graph(free, mud, 0.0), straight_line(free.shape, goal)
    runs = {eps: best_first(adj, h, start, goal, eps) for eps in np.round(np.arange(0.0, 1.0001, 0.1), 1)}
    assert all(abs(r["cost"] - runs[0.0]["cost"]) < 1e-9 for r in runs.values()) and f"{runs[0.0]['cost']:.2f}" == "29.80"
    assert len(runs[0.0]["closed"]) == 601 and len(runs[1.0]["closed"]) == 286
    # Section 2: the bound 2 * 25 = 50; the straight line stays below the true cost h* for every mud cost.
    assert cost_bound(2.0, 25.0) == 50.0 and cost_bound(1.0, 25.0) == 25.0
    free, mud, start, goal = swamp_map()
    h = straight_line(free.shape, goal)
    for w in (0.0, 0.5, 2.0, 6.0):
        assert np.all(h <= bellman_ford(grid_graph(free, mud, w), goal, reverse=True) + 1e-9)
    # Section 3: at eps = 4 the edge is f(a) = 1 + 4 * 9 = 37, the bound eps c* is 40, the wrong weighting 4 * 1 + 9 = 13,
    # and c* = 10. The splits 1 + 9, 5 + 5 and 9 + 1 of the road over a give the edge ratios 1.9, 1.5 and 1.1 at eps = 2.
    assert two_roads_threshold(4.0) == 37.0 and cost_bound(4.0, sum(two_roads_costs())) == 40.0
    assert priority(two_roads_costs()[1], two_roads_costs()[0], 4.0) == 13.0 and sum(two_roads_costs()) == 10.0
    assert best_first(*two_roads(36.5), 0, 2, 4.0)["path"] == [0, 2]
    assert best_first(*two_roads(37.5), 0, 2, 4.0)["path"] == [0, 1, 2]
    for costs, ratio in [((1.0, 9.0), 1.9), ((5.0, 5.0), 1.5), ((9.0, 1.0), 1.1)]:
        assert abs(two_roads_threshold(2.0, costs) / 10.0 - ratio) < 1e-12
        run = best_first(*two_roads(two_roads_threshold(2.0, costs) - 1e-6, costs), 0, 2, 2.0)
        assert run["path"] == [0, 2] and ratio - 1e-6 < run["cost"] / 10.0 < ratio


@app.function
def test_learning_design():
    seen = {t[0] for t in given_truths()}
    for nid, _, parents in idea_map():
        assert parents and all(p in seen for p in parents)
        seen.add(nid)
    for card in quiz_cards():
        options = quiz_options(card)
        assert card[2] in options and len(options) == 1 + len(card[3])
    assert sum(len(quiz_group(w)) for w in {c[0] for c in quiz_cards()}) == len(quiz_cards())


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dijkstra, A* and weighted A*

    A robot must drive from a start cell to a goal cell of a grid map. A planner searches the grid for the cheapest path.
    Dijkstra, A* and weighted A* run the same loop. They differ in one number: the weight $\varepsilon$ of the heuristic.

    | Where this idea lives in the repository | File |
    |---|---|
    | Path planning lesson, Freiburg sheet 11 | [`mobile_robotics/sheet11_planning/`](../../mobile_robotics/sheet11_planning/README.md) |
    | The search loop with the heuristic factor | [`mobile_robotics/sheet11_planning/helpers.py`](../../mobile_robotics/sheet11_planning/helpers.py) |
    | A* in the PoRA chapter 4 exercise | [`third_party/pora-exercises/ch04/exercises/a_star.py`](https://github.com/StanfordASL/pora-exercises/blob/main/ch04/exercises/a_star.py) |

    Notation: $g(n)$ is the cost of the best path from the start to cell $n$ that the search knows.
    The heuristic $h(n)$ estimates the cost from $n$ to the goal. $c^*$ is the cost of the cheapest path.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("footing")])
    mo.vstack(
        [
            mo.md(r"""
            ## Before you start

            These questions check what this notebook builds on. Pick an answer, then open its line below.
            A wrong answer names the notebook to read first.
            """),
            *footing_quiz,
        ]
    )
    return (footing_quiz,)


@app.cell(hide_code=True)
def _(footing_quiz, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("footing", footing_quiz.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## What this notebook takes as given

            These facts hold without exceptions. Every idea below rests on them.
            """),
            mo.md("| Id | Fact |\n|---|:---|\n" + "\n".join(f"| {t} | {s} |" for t, _, s in given_truths())),
            mo.mermaid(map_mermaid()),
            mo.md(r"""
            Read the map from the top. An arrow means: the upper box is needed for the lower box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One key picks the next cell

    A grid holds many paths from the start to the goal. Which cell should the planner look at next?
    The planner keeps a set of open cells: cells that it reached but did not close yet.
    Each step closes the open cell $n$ with the smallest key $f(n) = g(n) + \varepsilon\, h(n)$ (T4).
    Why two terms? $g(n)$ adds up the step costs so far (T2), and $h(n)$ guesses the cost still ahead.
    Then the planner checks each neighbor $n'$ of $n$ that it did not close yet.
    If $g(n) + c(n, n') < g(n')$, it stores that sum as $g(n')$ and makes $n$ the parent of $n'$.
    Sheet 11 writes this test in Ex 1 (c) and runs it for closed neighbors too.
    A step to one of the 8 neighbors costs its length, 1 or $\sqrt 2$ (T3). Here $h$ is the straight-line distance to the goal.
    $\varepsilon = 0$ gives Dijkstra (1959). $\varepsilon = 1$ gives A* (Hart, Nilsson and Raphael 1968).
    $\varepsilon > 1$ gives weighted A* (Pohl 1970, Artificial Intelligence 1). PoRA chapter 4 writes the A* key as equation (4.4).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    _lay = wall_layout()
    search = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f(n) &= g(n) + \note{e}{\tangle{eps}} \cdot h(n) \\"
                r"\text{goal} &= (" + str(_lay["goal_x"]) + r",\ \note{gy}{\tangle{gy}}),\quad "
                r"\text{wall: } y \in " + str(_lay["mid"]) + r" \pm \note{wl}{\tangle{wall}}"
                r"\end{aligned}"
            ),
            parameters={
                "eps": {"value": 1.0, "min_value": 0, "max_value": 5, "step": 0.1, "digits": 1, "color": WEIGHT},
                "gy": {"value": 10, "min_value": 0, "max_value": _lay["rows"] - 1, "step": 1, "digits": 0, "color": DATA},
                "wall": {"value": 6, "min_value": 0, "max_value": _lay["mid"] - 1, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "e": "weight on the heuristic: 0 gives Dijkstra",
                "gy": "height y of the goal cell",
                "wl": "wall cells on each side",
            },
            theme="light",
        )
    )
    return (search,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, search):
    _v, _v0 = search.values, search.committed_values
    _lay = wall_layout()
    _cols, _rows = _lay["cols"], _lay["rows"]
    _free, _mud, _start, _goal = wall_map(_v["gy"], _v["wall"])
    _adj = grid_graph(_free, _mud, 0.0)
    _h = straight_line(_free.shape, _goal)
    _run = best_first(_adj, _h, _start, _goal, _v["eps"])
    _dijkstra = best_first(_adj, _h, _start, _goal, 0.0)
    _astar = best_first(_adj, _h, _start, _goal, 1.0)
    if _v0 == _v:  # no drag in progress: no dashed line
        _before = []
    elif (_v0["gy"], _v0["wall"]) == (_v["gy"], _v["wall"]):
        _before = best_first(_adj, _h, _start, _goal, _v0["eps"])["path"]
    else:
        _f0, _m0, _s0, _g0 = wall_map(_v0["gy"], _v0["wall"])
        _before = best_first(grid_graph(_f0, _m0, 0.0), straight_line(_f0.shape, _g0), _s0, _g0, _v0["eps"])["path"]

    def _xy(cells):
        return [{"x": int(c % _cols), "y": int(c // _cols)} for c in cells]

    _closed = [{"x": int(c % _cols), "y": int(c // _cols), "g": float(_run["g"][c])} for c in _run["closed"]]
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            margin: 6,
            x: { domain: [-0.5, cols - 0.5], axis: null },
            y: { domain: [-0.5, rows - 0.5], axis: null },
            color: { type: "linear", domain: [0, gmax], range: ["#dbe7f8", "#246bce"], legend: true,
                     label: "g(n) of the closed cells", width: 320, marginLeft: 14 },
            marks: [
                Plot.frame({ stroke: "#bbbbbb" }),
                Plot.rect(closed, { x1: d => d.x - 0.5, x2: d => d.x + 0.5, y1: d => d.y - 0.5, y2: d => d.y + 0.5,
                                    fill: "g", inset: 0.5 }),
                Plot.rect(wall, { x1: d => d.x - 0.5, x2: d => d.x + 0.5, y1: d => d.y - 0.5, y2: d => d.y + 0.5,
                                  fill: "#6f5cbd" }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.line(path, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2.5 }),
                Plot.dot(start, { x: "x", y: "y", r: 6, fill: "#222222" }),
                Plot.dot(goal, { x: "x", y: "y", r: 6, fill: "#147a68" }),
            ],
        })
        """,
        variables={
            "closed": _closed,
            "wall": [{"x": int(x), "y": int(y)} for y, x in np.argwhere(~_free)],
            "path": _xy(_run["path"]),
            "before": _xy(_before),
            "start": _xy([_start]),
            "goal": _xy([_goal]),
            "cols": _cols,
            "rows": _rows,
            "gmax": max(c["g"] for c in _closed),
        },
        width=620,
        height=12 + 20 * _rows,
    )
    s1 = {
        "eps": _v["eps"],
        "closed": len(_run["closed"]),
        "free": int(_free.sum()),
        "dijkstra": len(_dijkstra["closed"]),
        "dijkstra_open": int(_free.sum()) - len(_dijkstra["closed"]),
        "astar": len(_astar["closed"]),
        "cost": _run["cost"],
        "c_star": _dijkstra["cost"],
    }
    mo.vstack(
        [
            search,
            map_plot,
            mo.md(
                rf"""
                Blue: the {s1["closed"]} closed cells of {s1["free"]} free cells, darker for a larger $g(n)$. Purple: the wall.
                Black dot: the start. Teal dot: the goal. Black line: the path, with cost {s1["cost"]:.2f}.
                While you drag, the dashed gray line shows the path from before the drag.
                A diagonal step may touch the corner of a wall cell, as in sheet 11.
                The C-space of sheet 11 keeps a real robot clear of the walls.
                """
            ),
        ],
        gap=0.6,
    )
    return (s1,)


@app.cell(hide_code=True)
def _(mo, s1):
    _spread = ""
    if s1["eps"] == 0:
        _spread = (
            r"Dijkstra closes every cell that costs less than $c^*$ to reach before it closes the goal. "
            rf"So the {s1['dijkstra_open']} free cells that stay open all cost at least $c^*$ to reach."
        )
    mo.md(rf"""
    **Analogy.** Dijkstra spreads like water from a spring, evenly in all directions.
    A* tilts the floor towards the goal, and weighted A* tilts it more.

    **Do.** Predict first, then drag to check:

    1. Drag $\varepsilon$ to 0. Which free cells will still be open when the goal closes?
    2. Raise $\varepsilon$ from 0 to 1. Does the path cost change? Do fewer cells close?
    3. Set the wall to 9. Compare $\varepsilon = 1$ with $\varepsilon = 3$. Does the path cost more than $c^*$, and by which factor?

    **Observe.** At $\varepsilon = {s1["eps"]:.1f}$ the search closes {s1["closed"]} cells. {_spread}
    On this map Dijkstra closes {s1["dijkstra"]} cells and A* closes {s1["astar"]}: {100 * (1 - s1["astar"] / s1["dijkstra"]):.0f} % fewer.
    The path costs {s1["cost"]:.2f}, and the cheapest path costs {s1["c_star"]:.2f}: the ratio is {s1["cost"] / s1["c_star"]:.3f}.
    Every $0 \le \varepsilon \le 1$ returns the cheapest path. Only a weight above 1 can make the path cost more.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_key = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_key])
    return (check_key,)


@app.cell(hide_code=True)
def _(check_key, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_key.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The price of a large weight

    Section 1 showed that every weight up to 1 returns the cheapest path. Why take a larger weight at all?
    A large $\varepsilon$ often closes fewer cells, but the path can cost more. How much more?
    For a consistent $h$ the answer fits in one line: $c(\text{path}) \le \varepsilon\, c^*$ for $\varepsilon \ge 1$.
    The map below adds mud. A step into a mud cell costs its length plus $w$ (T3).
    Sheet 11 uses the same step cost, with the occupancy probability in place of mud.
    The straight line still never overestimates, because no step costs less than its length (T1, T3).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    bound = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"c(\text{path}) &\le \note{e}{\tangle{eps}} \cdot c^* \\"
                r"c(p, q) &= \lVert q - p \rVert + \note{w}{\tangle{w}} \cdot \text{mud}(q)"
                r"\end{aligned}"
            ),
            parameters={
                "eps": {"value": 3.0, "min_value": 1, "max_value": 5, "step": 0.05, "digits": 2, "color": WEIGHT},
                "w": {"value": 2.0, "min_value": 0, "max_value": 6, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={
                "e": "weight on the heuristic, at least 1",
                "w": "extra cost of a step into mud",
            },
            theme="light",
        )
    )
    return (bound,)


@app.cell(hide_code=True)
def _(ObservablePlot, bound, mo):
    _v, _v0 = bound.values, bound.committed_values
    _lay = swamp_layout()
    _cols, _rows = _lay["cols"], _lay["rows"]
    _free, _mud, _start, _goal = swamp_map()
    _h = straight_line(_free.shape, _goal)
    _adj = grid_graph(_free, _mud, _v["w"])
    _eps_grid = np.round(np.arange(1.0, 5.0001, 0.05), 2)
    _ratios, _c_star = ratio_sweep(_adj, _h, _start, _goal, _eps_grid)
    _run = best_first(_adj, _h, _start, _goal, _v["eps"])
    _best = best_first(_adj, _h, _start, _goal, 1.0)
    if _v0 == _v:  # no drag in progress: no dashed line
        _before = []
    else:
        _adj0 = _adj if _v0["w"] == _v["w"] else grid_graph(_free, _mud, _v0["w"])
        _before = best_first(_adj0, _h, _start, _goal, _v0["eps"])["path"]

    def _xy(cells):
        return [{"x": int(c % _cols), "y": int(c // _cols)} for c in cells]

    swamp_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            margin: 6,
            x: { domain: [-0.5, cols - 0.5], axis: null },
            y: { domain: [-0.5, rows - 0.5], axis: null },
            marks: [
                Plot.frame({ stroke: "#bbbbbb" }),
                Plot.rect(mud, { x1: d => d.x - 0.5, x2: d => d.x + 0.5, y1: d => d.y - 0.5, y2: d => d.y + 0.5,
                                 fill: "#6f5cbd", fillOpacity: 0.3 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.line(path, { x: "x", y: "y", stroke: "#a23b78", strokeWidth: 5, strokeOpacity: 0.75 }),
                Plot.line(best, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1.8 }),
                Plot.dot(start, { x: "x", y: "y", r: 6, fill: "#222222" }),
                Plot.dot(goal, { x: "x", y: "y", r: 6, fill: "#147a68" }),
            ],
        })
        """,
        variables={
            "mud": [{"x": int(x), "y": int(y)} for y, x in np.argwhere(_mud)],
            "path": _xy(_run["path"]),
            "best": _xy(_best["path"]),
            "before": _xy(_before),
            "start": _xy([_start]),
            "goal": _xy([_goal]),
            "cols": _cols,
            "rows": _rows,
        },
        width=12 + 15 * _cols,
        height=12 + 15 * _rows,
    )
    _ratio = _run["cost"] / _c_star
    # The y axis ends a little above the largest ratio, so small steps stay readable. The bound line leaves it at the top.
    _ymax = max(2.0, 1.15 * max(float(_ratios.max()), _ratio))
    _exit = min(_ymax, 5.0)
    sweep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [1, 5], grid: true, label: "weight ε" },
            y: { domain: [1, ymax], grid: true, label: "c(path) / c*" },
            marks: [
                Plot.line([{ e: 1, r: 1 }, { e: 5, r: 5 }], { x: "e", y: "r", stroke: "#444444", strokeWidth: 1.5,
                                                              clip: true }),
                Plot.text([bound_label], { x: "e", y: "r", text: () => "bound: ratio = ε", fill: "#444444",
                                           fontSize: 12, textAnchor: label_anchor, dx: label_dx, dy: 10 }),
                Plot.line(sweep, { x: "e", y: "r", stroke: "#a23b78", strokeWidth: 2, curve: "step-after" }),
                Plot.dot([now], { x: "e", y: "r", r: 5, fill: "#a23b78" }),
            ],
        })
        """,
        variables={
            "sweep": [{"e": float(e), "r": float(r)} for e, r in zip(_eps_grid, _ratios)],
            "now": {"e": float(_v["eps"]), "r": float(_ratio)},
            "ymax": float(_ymax),
            "bound_label": {"e": float(_exit), "r": float(_exit)},
            "label_anchor": "start" if _exit < 4.0 else "end",
            "label_dx": 8 if _exit < 4.0 else -8,
        },
        width=400,
        height=280,
    )
    _top = int(np.argmax(_ratios))
    s2 = {
        "eps": _v["eps"],
        "w": _v["w"],
        "cost": _run["cost"],
        "c_star": _c_star,
        "ratio": _ratio,
        "limit": cost_bound(_v["eps"], _c_star),
        "cross": mud_crossing_cost(_v["w"]),
        "mud_cells": int(sum(_mud.flat[c] for c in _run["path"])),
        "closed": len(_run["closed"]),
        "closed_astar": len(_best["closed"]),
        "top_ratio": float(_ratios[_top]),
        "top_eps": float(_eps_grid[_top]),
    }
    mo.vstack(
        [
            bound,
            mo.hstack([swamp_plot, sweep_plot], justify="start", gap=1.5),
            mo.md(
                rf"""
                Left: purple cells are mud. Black: the cheapest path, with cost $c^* = {s2["c_star"]:.2f}$.
                Magenta: the path of the search with your $\varepsilon$, with cost {s2["cost"]:.2f}.
                While you drag, the dashed gray line shows the magenta path from before the drag.
                Right: the ratio $c(\text{{path}})/c^*$ for each $\varepsilon$ (magenta) and the bound (gray line). The dot marks your $\varepsilon$.
                """
            ),
        ],
        gap=0.6,
    )
    return (s2,)


@app.cell(hide_code=True)
def _(mo, s2):
    # The fixed example of Do 1: a mud cost that the screen does not show at load (the default is w = 2).
    _w = 1.0
    _free, _mud, _start, _goal = swamp_map()
    _c_w = best_first(grid_graph(_free, _mud, _w), straight_line(_free.shape, _goal), _start, _goal, 1.0)["cost"]
    _slack = ""
    if s2["mud_cells"] == 0 and s2["limit"] >= s2["cross"]:
        _slack = (
            rf"The bound allows the straight path through the mud, which costs {s2['cross']:.2f}. "
            r"The search still goes around the mud."
        )
    if s2["top_ratio"] < 1.0 + 1e-9:
        _sweep = r"Over the sweep the ratio stays 1 for every $\varepsilon$."
    else:
        _sweep = (
            rf"Over the sweep the largest ratio is {s2['top_ratio']:.3f}, at $\varepsilon = {s2['top_eps']:.2f}$. "
            rf"There the bound leaves a margin of {s2['top_eps'] - s2['top_ratio']:.2f}."
        )
    mo.md(rf"""
    **Analogy.** A delivery robot signs a contract: plan fast, but drive at most $\varepsilon$ times the best route.
    The search may use all of that slack, but never more.

    **Do.** Predict first, then drag to check:

    1. Set $w$ to {_w:g}. The straight path through the mud then costs {mud_crossing_cost(_w):g}, and $c^* = {_c_w:.2f}$. From which $\varepsilon$ on does the bound allow that path? Does the search take it there?
    2. Set $w$ to 0. What ratio do you expect for every $\varepsilon$?
    3. Drag $w$ to 6. Does the search still cross the mud for some $\varepsilon \le 5$?

    **Observe.** Now $c(\text{{path}}) = {s2["cost"]:.2f}$ and $c^* = {s2["c_star"]:.2f}$: the ratio is {s2["ratio"]:.3f}.
    The bound allows $\varepsilon\, c^* = {s2["limit"]:.2f}$. The magenta path steps into {s2["mud_cells"]} mud cells. {_slack}
    The search closes {s2["closed"]} cells, and A* closes {s2["closed_astar"]}.
    {_sweep}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bound = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_bound])
    return (check_bound,)


@app.cell(hide_code=True)
def _(check_bound, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_bound.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _sa, _at = two_roads_costs()
    mo.md(rf"""
    ## 3. The bound is tight: two roads

    Section 2 caps the cost of the path at $\varepsilon\, c^*$. Is that cap loose, or can a search come close to it?
    On the small graph below, the search loses almost the whole factor $\varepsilon$.
    The road from $s$ over $a$ to the goal $t$ costs ${_sa:g} + {_at:g} = {_sa + _at:g}$. It is the cheapest road.
    The heuristic is exact: $h(a) = {_at:g}$ and $h(s) = {_sa + _at:g}$. The direct road from $s$ to $t$ costs $c_B > {_sa + _at:g}$.
    After $s$ closes, $a$ and $t$ are open. The search compares their keys $f = g + \varepsilon\, h$:
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _sa, _at = two_roads_costs()
    _cb_min, _cb_max, _cb_step = two_roads_slider()
    roads = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f(a) &= " + f"{_sa:g}" + r" + \note{e}{\tangle{eps}} \cdot " + f"{_at:g}" + r" \\"
                r"f(t) &= \note{cb}{\tangle{cb}} + \tangle{eps} \cdot 0"
                r"\end{aligned}"
            ),
            parameters={
                "eps": {"value": 2.0, "min_value": 1, "max_value": 5, "step": 0.1, "digits": 1, "color": WEIGHT},
                "cb": {"value": 30.0, "min_value": _cb_min, "max_value": _cb_max, "step": _cb_step, "digits": 1,
                       "color": MODEL},
            },
            notes={
                "e": "weight on the heuristic",
                "cb": "cost of the direct road",
            },
            theme="light",
        )
    )
    return (roads,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, roads):
    _eps, _cb = roads.values["eps"], roads.values["cb"]
    _sa, _at = two_roads_costs()
    _cb_min, _cb_max, _ = two_roads_slider()
    _adj, _h = two_roads(_cb)
    _run = best_first(_adj, _h, 0, 2, _eps)
    _c_star = min(_cb, _sa + _at)
    _direct = _run["path"] == [0, 2]
    _fa, _ft = priority(_sa, _h[1], _eps), priority(_cb, _h[2], _eps)
    _nodes = {"s": (0.0, 0.0), "a": (1.6, 1.5), "t": (5.0, 0.0)}

    def _road(names):
        return [{"x": _nodes[k][0], "y": _nodes[k][1]} for k in names]

    road_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            margin: 30,
            x: { domain: [-0.4, 5.4], axis: null },
            y: { domain: [-0.75, 2.05], axis: null },
            marks: [
                Plot.line(taken, { x: "x", y: "y", stroke: "#a23b78", strokeWidth: 12, strokeOpacity: 0.45 }),
                Plot.line(direct, { x: "x", y: "y", stroke: "#999999", strokeWidth: 2 }),
                Plot.line(cheap, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot(nodes, { x: "x", y: "y", r: 14, fill: "fill", stroke: "white", strokeWidth: 2 }),
                Plot.text(nodes, { x: "x", y: "y", text: "name", fill: "white", fontSize: 14, fontWeight: "bold" }),
                Plot.text(labels, { x: "x", y: "y", text: "text", fill: "fill", fontSize: 13 }),
            ],
        })
        """,
        variables={
            "taken": _road(["s", "t"] if _direct else ["s", "a", "t"]),
            "direct": _road(["s", "t"]),
            "cheap": _road(["s", "a", "t"]),
            "nodes": [{"x": _nodes[k][0], "y": _nodes[k][1], "name": k, "fill": c}
                      for k, c in [("s", "#222222"), ("a", "#222222"), ("t", "#147a68")]],
            "labels": [
                {"x": 0.55, "y": 0.95, "text": f"{_sa:g}", "fill": "#222222"},
                {"x": 3.55, "y": 0.95, "text": f"{_at:g}", "fill": "#222222"},
                {"x": 2.5, "y": -0.3, "text": f"direct road: {_cb:.1f}", "fill": "#6f5cbd"},
                {"x": 1.6, "y": 1.9, "text": f"f(a) = {_fa:.1f}", "fill": "#444444"},
                {"x": 5.0, "y": -0.6, "text": f"f(t) = {_ft:.1f}", "fill": "#444444"},
            ],
        },
        width=420,
        height=260,
    )
    _c_grid = np.round(np.arange(_cb_min, _cb_max + 1e-4, 0.25), 2)
    _sweep, _direct_grid = two_roads_sweep(_eps, _c_grid)
    _edge = two_roads_threshold(_eps)
    _ratio = _run["cost"] / _c_star
    tooth_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [10, 50], grid: true, label: "cost of the direct road" },
            y: { domain: [0.8, 5.2], grid: true, label: "c(path) / c*" },
            marks: [
                Plot.ruleY([eps], { stroke: "#444444", strokeWidth: 1.5 }),
                Plot.text([{ x: 44, y: eps }], { x: "x", y: "y", text: () => "bound ε", dy: -9, fill: "#444444",
                                                 fontSize: 12 }),
                Plot.line(sweep, { x: "c", y: "r", z: "road", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot([now], { x: "c", y: "r", r: 5, fill: "#a23b78" }),
            ],
        })
        """,
        variables={
            "sweep": [{"c": float(c), "r": float(r), "road": "direct" if d else "cheap"}
                      for c, r, d in zip(_c_grid, _sweep, _direct_grid)],
            "now": {"c": float(_cb), "r": float(_ratio)},
            "eps": float(_eps),
        },
        width=420,
        height=260,
    )
    s3 = {
        "eps": _eps,
        "cb": _cb,
        "fa": _fa,
        "ft": _ft,
        "tie": bool(_fa == _ft),
        "first": "t" if _run["closed"][1] == 2 else "a",
        "direct": _direct,
        "cost": _run["cost"],
        "ratio": _ratio,
        "edge": _edge,
        "peak": _edge / (_sa + _at),
    }
    mo.vstack(
        [
            roads,
            mo.hstack([road_plot, tooth_plot], justify="start", gap=1.5),
            mo.md(
                rf"""
                Left: the two roads and their costs. Black: the cheapest road, over $a$. Gray: the direct road.
                Magenta band: the road that the search returns, with cost {s3["cost"]:.1f}.
                Right: the ratio $c(\text{{path}})/c^*$ for each cost $c_B$ of the direct road (magenta) and the bound $\varepsilon$ (gray line).
                The dot marks your $c_B$.
                """
            ),
        ],
        gap=0.6,
    )
    return (s3,)


@app.cell(hide_code=True)
def _(mo, s3):
    _road = "direct road" if s3["direct"] else "road over $a$"
    if s3["direct"]:
        _why = (
            r"The direct road wins because $c_B < f(a)$. "
            rf"Its ratio stays below $f(a)/c^* = {s3['peak']:.3f}$, which is {100 * s3['peak'] / s3['eps']:.1f} % of the bound."
        )
    elif s3["eps"] < 1.0 + 1e-9:
        _why = (
            rf"At $\varepsilon = 1$ the key $f(a) = {s3['fa']:.2f}$ is the true cost of the road over $a$. "
            r"A direct road wins only if it costs less."
        )
    elif s3["tie"]:
        _why = r"The two keys tie. The search closes $a$ first, because $a$ has the smaller cell number."
    else:
        _why = ""
    mo.md(rf"""
    **Analogy.** A tired hiker counts each kilometer still ahead $\varepsilon$ times.
    She prefers a long road that ends at the hut to a shorter road with most of its kilometers ahead.

    **Do.** Predict first, then drag to check:

    1. Set $\varepsilon$ to 3. Below which $c_B$ will the search take the direct road?
    2. Set $c_B$ one step below that edge. How close does the ratio come to $\varepsilon$?
    3. Set $\varepsilon$ to 1. Can a direct road win now?

    **Observe.** Now $f(a) = {s3["fa"]:.2f}$ and $f(t) = {s3["ft"]:.2f}$.
    The search closes ${s3["first"]}$ first and returns the {_road}, with cost {s3["cost"]:.2f}.
    The ratio is {s3["ratio"]:.3f}, and the bound is $\varepsilon = {s3["eps"]:.1f}$. {_why}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_roads = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_roads])
    return (check_roads,)


@app.cell(hide_code=True)
def _(check_roads, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_roads.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _sa, _at = two_roads_costs()
    mo.accordion(
        {
            "Derivation: every weight from 0 to 1 returns the cheapest path": mo.md(r"""
            Why ask more of $h$ than a guess? The search never opens a closed cell again.
            So each cell must close with its final $g$.
            The straight-line $h$ is consistent: $h(n) \le c(n, n') + h(n')$ for each step $n \to n'$, and $h(\text{goal}) = 0$.
            Hart, Nilsson and Raphael (1968) call this the consistency assumption.
            Sheet 11 defines it in [Ex 2 (a)](../../mobile_robotics/sheet11_planning/README.md#ex-2-a-the-properties-of-the-heuristic).
            For $0 \le \varepsilon \le 1$ the weighted heuristic $\varepsilon\, h$ is consistent too:

            $$\varepsilon\, h(n) \le \varepsilon\, c(n, n') + \varepsilon\, h(n') \le c(n, n') + \varepsilon\, h(n').$$

            Why follow one path? Any path to a cell competes with its $g$, and its cost adds up step by step (T2).
            Take a path $P$ from the start, and let $P(x)$ be its cost up to a cell $x$ on it.
            Add $P(x)$ to both sides of the line above: the key $P(x) + \varepsilon\, h(x)$ never falls along $P$.
            Why induction? The cells close one at a time, so check them in that order.
            The start closes first, with $g = 0$. Assume that every cell closed so far has its final $g$.
            Let $n$ be the next cell to close, and $P$ any path from the start to $n$.
            Let $m$ be the first cell of $P$ that the search did not close. Let $p$ be the cell before $m$ on $P$.
            By the assumption, $g(p) \le P(p)$. When $p$ closed, the update made $g(m) \le g(p) + c(p, m) \le P(m)$.
            The search picks $n$, and $m$ is open, so $f(n) \le f(m)$. The key of $P$ grows from $m$ to $n$:

            $$g(n) + \varepsilon\, h(n) = f(n) \le f(m) \le P(m) + \varepsilon\, h(m) \le P(n) + \varepsilon\, h(n).$$

            So $g(n) \le P(n)$ for every path $P$. The value $g(n)$ is the cost of a real path, so it is the cheapest cost.
            By induction, the $g$ of each closed cell is final, and the goal closes with $g = c^*$.
            The tests `test_dijkstra_g_equals_bellman_ford` and `test_small_weights_return_the_optimum` compare with Bellman-Ford.
            """),
            "Derivation: the straight line never overestimates": mo.md(r"""
            Why compare costs with lengths? $h$ is a length, and no step costs less than its length (T3).
            Each step costs $\lVert q - p\rVert + w\,\text{mud}(q) \ge \lVert q - p\rVert$, because $w \ge 0$.
            Add the steps of any path from $n$ to the goal (T2). Its cost is at least its length.
            Its length is at least the straight line (T1). So $h(n) \le h^*(n)$, the true cost to the goal: $h$ is admissible.
            The triangle inequality gives $h(n) \le \lVert n' - n\rVert + h(n') \le c(n, n') + h(n')$: $h$ is consistent.
            Sheet 11 gives the same argument in Ex 2 (b).
            The test `test_straight_line_is_admissible_and_consistent` computes $h^*$ with Bellman-Ford and checks every step.
            """),
            "Derivation: the bound on the path cost": mo.md(r"""
            Why look at a cheapest path? Until the goal closes, one cell of that path stays open.
            So the goal closes with a key no larger than the key of that cell (T4).
            Take a cheapest path $\pi^*$. Before the goal closes, some cell $n$ of $\pi^*$ is open with its cheapest cost $g^*(n)$.
            Admissibility and $\varepsilon \ge 1$ give

            $$f(n) = g^*(n) + \varepsilon\, h(n) \le g^*(n) + \varepsilon\, h^*(n) \le \varepsilon\,\big(g^*(n) + h^*(n)\big) = \varepsilon\, c^*.$$

            The goal closes before $n$, so $c(\text{path}) = g(\text{goal}) = f(\text{goal}) \le f(n) \le \varepsilon\, c^*$.
            Likhachev, Gordon and Thrun (NIPS 2003) cite Pearl's book *Heuristics* (1984) for this bound.
            This sketch lets the search open a closed cell again. Our search never does that, as in sheet 11.
            For a consistent $h$ the bound still holds: their Theorem 1 states it for ARA*.
            ARA* also lowers the $g$ of a closed cell, but it never expands that cell again.
            So that change reaches no open cell, and the proof carries over to our search.
            The test `test_weighted_search_keeps_the_bound` checks it on seeded random maps with mud.
            """),
            "Derivation: the two roads reach the bound": mo.md(rf"""
            Why two roads? The key counts the cost ahead $\varepsilon$ times, and the cost behind only once.
            So a road with most of its cost ahead looks worse than it is.
            After $s$ closes, $a$ is open with $f(a) = {_sa:g} + {_at:g}\,\varepsilon$, and $t$ is open with $f(t) = c_B$.
            The search closes $t$ first and takes the direct road if $c_B < {_sa:g} + {_at:g}\,\varepsilon$.
            Then the ratio is $c_B / c^* < ({_sa:g} + {_at:g}\,\varepsilon) / {_sa + _at:g} \le \varepsilon$, because $\varepsilon \ge 1$.
            Give the first step the cost $\delta$ and the second step $c^* - \delta$.
            Then the ratio comes up to $\varepsilon - \delta\,(\varepsilon - 1)/c^*$, and to $\varepsilon$ itself for $\delta \to 0$.
            So no factor smaller than $\varepsilon$ holds on every graph. This small graph is our own example.
            The test `test_two_roads_reach_the_bound` lists all paths of the graph by brute force.
            It also checks the ratio for three values of $\delta$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _eps, _c_star, _seen = 1.5, 40.0, 63.0
    _limit = cost_bound(_eps, _c_star)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Your robot plans with weighted A* at $\varepsilon = {_eps:g}$ and the straight-line heuristic.
            The cheapest path to the dock costs {_c_star:.0f} m.
            Can a correct planner return a path of {_seen:.0f} m? Explain with the bound. Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"No. Each step costs at least its length, so the straight-line $h$ is consistent. "
                        rf"The bound gives $c(\text{{path}}) \le \varepsilon\, c^* = {_eps:g} \cdot {_c_star:.0f} = {_limit:.0f}$ m. "
                        rf"A path of {_seen:.0f} m means a bug, for example $h$ and the step costs in different units."
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the bound.
            Then read [Ex 2 (c)](../../mobile_robotics/sheet11_planning/README.md#ex-2-c-inflate-the-heuristic) of the sheet 11 README.
            Also read deck `19-pathplanning` p37-38 of the Freiburg course (private copy).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 5. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
