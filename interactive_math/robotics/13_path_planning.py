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

    eps = 0: Dijkstra (1959). eps = 1: A* (Hart, Nilsson and Raphael 1968). eps > 1: weighted A* (Pohl 1970).
    """
    return g + eps * h


@app.function
def cost_bound(eps, c_star):
    """The largest path cost that the search may return with a consistent h: max(eps, 1) c*.

    Pohl (1970) for eps > 1. Likhachev, Gordon and Thrun (ARA*, NIPS 2003) for a search that never reopens a cell.
    """
    return max(eps, 1.0) * c_star


@app.function
def grid_graph(free, mud, w):
    """The 8-connected grid as an adjacency list of (cell, cost) pairs. Cell (x, y) has the number y * width + x.

    A step p -> q into a free cell q costs ||q - p|| + w mud(q): 1 or sqrt(2), plus w if q is mud.
    Sheet 11 uses the same step cost with the occupancy probability in place of mud (README, Ex 1 (b)).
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

    Each step closes the open cell with the smallest f = g + eps h (on a tie: the smallest cell number)
    and lowers the cost g of its neighbours that are not closed. A closed cell never opens again, as in sheet 11.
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
    """Section 1 grid: (free cells, mud cells, start, goal). The wall covers y = 10 - half ... 10 + half."""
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
def ratio_sweep(adj, h, start, goal, eps_values):
    """c(path) / c* of the search for each eps in eps_values, and c*. A* (eps = 1) gives c* for a consistent h."""
    c_star = best_first(adj, h, start, goal, 1.0)["cost"]
    return np.array([best_first(adj, h, start, goal, e)["cost"] / c_star for e in eps_values]), c_star


@app.function
def two_roads_costs():
    """Section 3: the costs of the two steps of the cheap road, s -> a and a -> t."""
    return 1.0, 9.0


@app.function
def two_roads(c_b):
    """Section 3 graph: s = 0, a = 1, t = 2. Roads s-a and a-t (two_roads_costs) and the direct road s-t (c_b).

    h = (sa + at, at, 0) is the exact cost to t when c_b >= sa + at, so h is admissible and consistent.
    Returns (adjacency list, h).
    """
    sa, at = two_roads_costs()
    adj = [[(1, sa), (2, c_b)], [(0, sa), (2, at)], [(0, c_b), (1, at)]]
    return adj, np.array([sa + at, at, 0.0])


@app.function
def two_roads_threshold(eps):
    """The search takes the direct road if c_b < f(a) = g(a) + eps h(a) = sa + eps at (closed form)."""
    sa, at = two_roads_costs()
    return priority(sa, at, eps)


@app.function
def two_roads_sweep(eps, c_values):
    """The ratio c(path) / c* of the search on the two roads, for each direct-road cost in c_values."""
    c_cheap = sum(two_roads_costs())
    out = []
    for c_b in c_values:
        adj, h = two_roads(c_b)
        out.append(best_first(adj, h, 0, 2, eps)["cost"] / min(c_b, c_cheap))
    return np.array(out)


@app.function
def bellman_ford(adj, source, reverse=False):
    """Independent check: Bellman-Ford in min-plus matrix form. The cheapest cost from `source` to every cell.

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
         "eps = 0: Dijkstra. eps = 1: A*. eps > 1: weighted A*. With a consistent h, every eps <= 1 returns the cheapest path."),
        ("What does weighted A* promise about the cost of its path?",
         "With a consistent h: c(path) <= eps c*. It often closes fewer cells and loses at most the factor eps."),
        ("Why is the straight-line distance admissible on a grid with mud?",
         "Each step costs its length plus a mud term >= 0. No path to the goal is shorter than the straight line."),
        ("Is the bound c(path) <= eps c* tight?",
         "Yes. Two roads: a cheap road with work left, and a dear direct road. The search takes the dear road up to almost eps c*."),
        ("Your search never opens a closed cell again. What must h satisfy so that A* stays optimal?",
         "Consistency: h(n) <= c(n, n') + h(n') for each step, and h(goal) = 0. Admissibility alone is not enough."),
    ]


@app.function
def test_grid_graph_counts_the_8_neighbourhood():
    # Closed form for an all-free r x c grid: r(c-1) + c(r-1) straight and 2(r-1)(c-1) diagonal neighbour pairs.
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


@app.function
def test_dijkstra_g_equals_bellman_ford():
    # Seeded maps: the inputs are fixed and the claim is a theorem, so a failure means a bug, never chance.
    for seed in range(8):
        free, mud = random_map(seed)
        adj = grid_graph(free, mud, 3.0)
        goal = free.size - 1
        run = best_first(adj, straight_line(free.shape, goal), 0, goal, 0.0)
        ref = bellman_ford(adj, 0)
        for cell in run["closed"]:
            assert abs(run["g"][cell] - ref[cell]) < 1e-9
        assert run["cost"] == ref[goal] or abs(run["cost"] - ref[goal]) < 1e-9


@app.function
def test_small_weights_return_the_optimum():
    # For eps <= 1 the key eps h is consistent, so the search returns c*. Bellman-Ford gives c* on its own.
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

    for eps in (1.0, 1.5, 2.0, 3.0, 5.0):
        edge = two_roads_threshold(eps)
        for c_b in (edge - 1e-6, edge + 1e-6, 10.0, 30.0, 50.0):
            if c_b < 10.0:
                continue
            adj, h = two_roads(c_b)
            c_star = min(simple_paths(adj, 0, 2))
            for node in range(3):
                assert h[node] <= min(simple_paths(adj, node, 2)) + 1e-12
            assert all(h[p] <= c + h[q] + 1e-12 for p in range(3) for q, c in adj[p])
            run = best_first(adj, h, 0, 2, eps)
            assert abs(run["cost"] - (c_b if c_b < edge else c_star)) < 1e-9
            assert run["cost"] <= cost_bound(eps, c_star) + 1e-9
        # Just below the edge the ratio comes within (eps - 1) / 10 of the bound.
        assert (edge - 1e-6) / 10.0 >= eps - (eps - 1.0) / 10.0 - 1e-6


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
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
    | A* in the PoRA chapter 4 exercise | [`pora_solutions/ch04/exercises/a_star.py`](../../pora_solutions/ch04/exercises/a_star.py) |

    Notation: $g(n)$ is the cost of the best path from the start to cell $n$ that the search knows.
    The heuristic $h(n)$ estimates the cost from $n$ to the goal. $c^*$ is the cost of the cheapest path.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One key picks the next cell

    The planner keeps a set of open cells: cells that it reached but did not close yet.
    Each step closes the open cell with the smallest key $f(n) = g(n) + \varepsilon\, h(n)$. Then it updates the neighbours of that cell.
    A step to one of the 8 neighbours costs its length, 1 or $\sqrt 2$. Here $h$ is the straight-line distance to the goal.
    $\varepsilon = 0$ gives Dijkstra (1959). $\varepsilon = 1$ gives A* (Hart, Nilsson and Raphael 1968).
    $\varepsilon > 1$ gives weighted A* (Pohl 1970). PoRA chapter 4 writes the A* key as equation (4.4).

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
                "wl": "half-length of the wall, in cells",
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
    if (_v0["gy"], _v0["wall"]) == (_v["gy"], _v["wall"]):
        _before = best_first(_adj, _h, _start, _goal, _v0["eps"])
    else:
        _f0, _m0, _s0, _g0 = wall_map(_v0["gy"], _v0["wall"])
        _before = best_first(grid_graph(_f0, _m0, 0.0), straight_line(_f0.shape, _g0), _s0, _g0, _v0["eps"])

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
            "before": _xy(_before["path"]),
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
                The dashed gray line is the path before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (s1,)


@app.cell(hide_code=True)
def _(mo, s1):
    mo.md(rf"""
    **Analogy.** Dijkstra spreads like water from a spring, evenly in all directions.
    A* tilts the floor towards the goal, and weighted A* tilts it more.

    **Do.** Predict first, then drag to check:

    1. Drag $\varepsilon$ to 0. What shape will the blue region take?
    2. Raise $\varepsilon$ from 0 to 1. Does the path cost change? Do fewer cells close?
    3. Set the wall to 9 and $\varepsilon$ to 3. Does the path get cheaper or dearer?

    **Observe.** At $\varepsilon = {s1["eps"]:.1f}$ the search closes {s1["closed"]} cells.
    On this map Dijkstra closes {s1["dijkstra"]} cells and A* closes {s1["astar"]}: {100 * (1 - s1["astar"] / s1["dijkstra"]):.0f} % fewer.
    The path costs {s1["cost"]:.2f}, and the cheapest path costs {s1["c_star"]:.2f}: the ratio is {s1["cost"] / s1["c_star"]:.3f}.
    Every $\varepsilon \le 1$ returns the cheapest path. Only a weight above 1 can make the path dearer.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The price of a large weight

    A large $\varepsilon$ often closes fewer cells, but the path can cost more. How much more?
    For a consistent $h$ the answer fits in one line: $c(\text{path}) \le \varepsilon\, c^*$ for $\varepsilon \ge 1$.
    The map below adds mud. A step into a mud cell costs its length plus $w$.
    Sheet 11 uses the same step cost, with the occupancy probability in place of mud.
    The straight line still never overestimates, because no step costs less than its length.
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
    _adj0 = _adj if _v0["w"] == _v["w"] else grid_graph(_free, _mud, _v0["w"])
    _before = best_first(_adj0, _h, _start, _goal, _v0["eps"])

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
            "before": _xy(_before["path"]),
            "start": _xy([_start]),
            "goal": _xy([_goal]),
            "cols": _cols,
            "rows": _rows,
        },
        width=12 + 15 * _cols,
        height=12 + 15 * _rows,
    )
    _ratio = _run["cost"] / _c_star
    sweep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [1, 5], grid: true, label: "weight ε" },
            y: { domain: [1, 5], grid: true, label: "c(path) / c*" },
            marks: [
                Plot.line([{ e: 1, r: 1 }, { e: 5, r: 5 }], { x: "e", y: "r", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.text([{ e: 3.55, r: 4.15 }], { x: "e", y: "r", text: () => "bound: ratio = ε", fill: "#444444",
                                                    rotate: -38, fontSize: 12 }),
                Plot.line(sweep, { x: "e", y: "r", stroke: "#a23b78", strokeWidth: 2, curve: "step-after" }),
                Plot.dot([now], { x: "e", y: "r", r: 5, fill: "#a23b78" }),
            ],
        })
        """,
        variables={
            "sweep": [{"e": float(e), "r": float(r)} for e, r in zip(_eps_grid, _ratios)],
            "now": {"e": float(_v["eps"]), "r": float(_ratio)},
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
                The dashed gray line is the magenta path before your last drag.
                Right: the ratio $c(\text{{path}})/c^*$ for each $\varepsilon$ (magenta) and the bound (gray line). The dot marks your $\varepsilon$.
                """
            ),
        ],
        gap=0.6,
    )
    return (s2,)


@app.cell(hide_code=True)
def _(mo, s2):
    mo.md(rf"""
    **Analogy.** A delivery robot signs a contract: plan fast, but drive at most $\varepsilon$ times the best route.
    The search may use all of that slack, but never more.

    **Do.** Predict first, then drag to check:

    1. Lower $\varepsilon$ step by step. At which $\varepsilon$ does the magenta path leave the mud?
    2. Set $w$ to 0. What ratio do you expect for every $\varepsilon$?
    3. Drag $w$ to 6. Does the search still cross the mud for some $\varepsilon \le 5$?

    **Observe.** Now $c(\text{{path}}) = {s2["cost"]:.2f}$ and $c^* = {s2["c_star"]:.2f}$: the ratio is {s2["ratio"]:.3f}.
    The bound allows $\varepsilon\, c^* = {s2["limit"]:.2f}$. The magenta path steps into {s2["mud_cells"]} mud cells.
    The search closes {s2["closed"]} cells, and A* closes {s2["closed_astar"]}.
    Over the sweep the largest ratio is {s2["top_ratio"]:.3f}, at $\varepsilon = {s2["top_eps"]:.2f}$. There the bound leaves a margin of {s2["top_eps"] - s2["top_ratio"]:.2f}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _sa, _at = two_roads_costs()
    mo.md(rf"""
    ## 3. The bound is tight: two roads

    Is the bound loose? On the small graph below, the search loses almost the whole factor $\varepsilon$.
    The road from $s$ over $a$ to the goal $t$ costs ${_sa:g} + {_at:g} = {_sa + _at:g}$. It is the cheapest road.
    The heuristic is exact: $h(a) = {_at:g}$ and $h(s) = {_sa + _at:g}$. The direct road from $s$ to $t$ costs $c_B$.
    After $s$ closes, $a$ and $t$ are open. The search compares their keys $f = g + \varepsilon\, h$:
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _sa, _at = two_roads_costs()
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
                "cb": {"value": 18.5, "min_value": _sa + _at, "max_value": 50, "step": 0.5, "digits": 1, "color": MODEL},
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
                {"x": 2.5, "y": -0.3, "text": f"c_B = {_cb:.1f}", "fill": "#6f5cbd"},
                {"x": 1.6, "y": 1.9, "text": f"f(a) = {_fa:.1f}", "fill": "#444444"},
                {"x": 5.0, "y": -0.6, "text": f"f(t) = {_ft:.1f}", "fill": "#444444"},
            ],
        },
        width=420,
        height=260,
    )
    _c_grid = np.round(np.arange(_sa + _at, 50.0001, 0.25), 2)
    _sweep = two_roads_sweep(_eps, _c_grid)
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
            "sweep": [{"c": float(c), "r": float(r), "road": "direct" if c < _edge else "cheap"}
                      for c, r in zip(_c_grid, _sweep)],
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
    mo.md(rf"""
    **Analogy.** A tired hiker counts each kilometre still ahead $\varepsilon$ times.
    She prefers a long road that ends at the hut over a shorter road with a climb still ahead.

    **Do.** Predict first, then drag to check:

    1. Keep $\varepsilon = 2$. What is the largest $c_B$ that the search still takes?
    2. Put $c_B$ one step below that value. How close does the ratio come to $\varepsilon$?
    3. Set $\varepsilon$ to 1. Can a direct road win now?

    **Observe.** Now $f(a) = {s3["fa"]:.2f}$ and $f(t) = {s3["ft"]:.2f}$.
    The search closes ${s3["first"]}$ first and returns the {_road}, with cost {s3["cost"]:.2f}.
    The ratio is {s3["ratio"]:.3f}, and the bound is $\varepsilon = {s3["eps"]:.1f}$.
    The direct road wins for every $c_B$ below {s3["edge"]:.2f}.
    Below that edge the ratio climbs to almost {s3["peak"]:.3f}, which is {100 * s3["peak"] / s3["eps"]:.1f} % of the bound.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _sa, _at = two_roads_costs()
    mo.accordion(
        {
            "Derivation: every weight up to 1 returns the cheapest path": mo.md(r"""
            The straight-line $h$ is consistent: $h(n) \le c(n, n') + h(n')$ for each step $n \to n'$, and $h(\text{goal}) = 0$.
            For $0 \le \varepsilon \le 1$ the weighted heuristic $\varepsilon\, h$ is consistent too:

            $$\varepsilon\, h(n) \le \varepsilon\, c(n, n') + \varepsilon\, h(n') \le c(n, n') + \varepsilon\, h(n').$$

            Add $g(n)$ on both sides. Along a path $g(n') = g(n) + c(n, n')$, so $f(n') \ge f(n)$: the key never falls.
            Now take the cell $n$ that closes next, and any path from the start to $n$.
            That path leaves the closed cells at some open cell $m$, with $f(m) \ge f(n)$.
            Its key grows along the rest of the path. So the path reaches $n$ with a key of at least $f(n)$.
            So no path to $n$ costs less than $g(n)$, and the $g$ of a closed cell is final. The goal closes with $g = c^*$.
            The tests `test_dijkstra_g_equals_bellman_ford` and `test_small_weights_return_the_optimum` compare with Bellman-Ford.
            """),
            "Derivation: the straight line never overestimates": mo.md(r"""
            Each step costs $\lVert q - p\rVert + w\,\text{mud}(q) \ge \lVert q - p\rVert$, because $w \ge 0$.
            Add the steps of any path from $n$ to the goal. Its cost is at least its length.
            Its length is at least the straight line. So $h(n) \le h^*(n)$, the true cost to the goal: $h$ is admissible.
            The triangle inequality gives $h(n) \le \lVert n' - n\rVert + h(n') \le c(n, n') + h(n')$: $h$ is consistent.
            The test `test_straight_line_is_admissible_and_consistent` computes $h^*$ with Bellman-Ford and checks every step.
            """),
            "Derivation: the bound on the path cost": mo.md(r"""
            Take a cheapest path $\pi^*$. Before the goal closes, some cell $n$ of $\pi^*$ is open with its cheapest cost $g^*(n)$.
            Admissibility and $\varepsilon \ge 1$ give

            $$f(n) = g^*(n) + \varepsilon\, h(n) \le g^*(n) + \varepsilon\, h^*(n) \le \varepsilon\,\big(g^*(n) + h^*(n)\big) = \varepsilon\, c^*.$$

            The goal closes before $n$, so $c(\text{path}) = g(\text{goal}) = f(\text{goal}) \le f(n) \le \varepsilon\, c^*$ (Pohl 1970).
            This sketch lets the search open a closed cell again. Our search never does that, as in sheet 11.
            For a consistent $h$ the bound still holds: Likhachev, Gordon and Thrun prove it for ARA* (NIPS 2003).
            The test `test_weighted_search_keeps_the_bound` checks it on seeded random maps with mud.
            """),
            "Derivation: the two roads reach the bound": mo.md(rf"""
            After $s$ closes, $a$ is open with $f(a) = {_sa:g} + {_at:g}\,\varepsilon$, and $t$ is open with $f(t) = c_B$.
            The search closes $t$ first and takes the direct road if $c_B < {_sa:g} + {_at:g}\,\varepsilon$.
            Then the ratio is $c_B / c^* < ({_sa:g} + {_at:g}\,\varepsilon) / {_sa + _at:g} \le \varepsilon$, because $\varepsilon \ge 1$.
            Give the first step the cost $\delta$ and the second step $c^* - \delta$.
            Then the ratio comes up to $\varepsilon - \delta\,(\varepsilon - 1)/c^*$, and to $\varepsilon$ itself for $\delta \to 0$.
            So no factor smaller than $\varepsilon$ holds on every graph.
            The test `test_two_roads_reach_the_bound` lists all paths of the graph by brute force and compares.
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

            **Teach back.** Your robot plans with weighted A*, $\varepsilon = {_eps:g}$ and the straight-line heuristic.
            The cheapest path to the dock costs {_c_star:.0f} m. The planner returns a path of {_seen:.0f} m.
            Can a correct planner do that? What would $\varepsilon = 1$ return? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"No. The bound allows at most $\varepsilon\, c^* = {_eps:g} \cdot {_c_star:.0f} = {_limit:.0f}$ m. "
                        rf"A path of {_seen:.0f} m means a bug, or an $h$ that is not consistent. "
                        rf"With $\varepsilon = 1$ the planner returns the cheapest path: {_c_star:.0f} m."
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the bound.
            Then read Ex 2 (c) of the sheet 11 README and deck `19-pathplanning` p37-38 of the Freiburg course (private copy).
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
