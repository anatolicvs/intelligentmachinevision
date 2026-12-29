# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np

    # The task of third_party/pora-exercises/ch04/exercises/rrt.ipynb: a 10 by 10 square with four boxes (x_min, y_min, x_max, y_max).
    BOXES = np.array([[2, 2, 4, 3], [6, 7, 8, 8], [6, 3, 8, 5], [2, 5, 4, 7]], float)
    CORNERS = BOXES[:, [[0, 1], [2, 1], [2, 3], [0, 3]]]
    START, GOAL = np.array([1.0, 9.0]), np.array([9.0, 1.0])
    MU = 100.0 - np.prod(BOXES[:, 2:] - BOXES[:, :2], axis=1).sum()   # the free area
    FLOOR = 2 * np.sqrt(13) + 2 * np.sqrt(5)   # the way (1,9), (4,7), (6,3), (9,1) around two corners; see test_roadmap
    SEED = 0   # the course sets no seed. With np.random.seed(SEED) its code gives the runs of this page.


@app.function
def free_motion(a, b):
    """True where the straight segment from a to b touches no box. Rows are segments."""
    # from the solved exercise third_party/pora-exercises/ch04/exercises/rrt.py, is_free_motion: the shapely call became a separating-axis test
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    gap = ((np.maximum(a, b)[:, None] < BOXES[:, :2]) | (np.minimum(a, b)[:, None] > BOXES[:, 2:])).any(2)
    d = (b - a)[:, None, None]
    side = (CORNERS[..., 0] - a[:, None, None, 0]) * d[..., 1] - (CORNERS[..., 1] - a[:, None, None, 1]) * d[..., 0]
    return (gap | (side.min(2) * side.max(2) > 0)).all(1)   # free: a gap along x or y, or all 4 corners on one side


@app.function
def steer_towards(x1, x2, eps):
    # from the solved exercise third_party/pora-exercises/ch04/exercises/rrt.py, GeometricRRT.steer_towards
    dist = np.linalg.norm(x2 - x1)
    return x2 if dist < eps else x1 + eps * (x2 - x1) / dist


@app.function
def rrt(eps, max_iters, seed, star=False, goal_bias=0.05):
    # from the solved exercise third_party/pora-exercises/ch04/exercises/rrt.py: RRT.solve, and RRT.solve_optimal for the lines under `if star`
    rng = np.random.RandomState(seed)
    P, parent, cost = np.zeros((max_iters + 1, 2)), np.full(max_iters + 1, -1), np.zeros(max_iters + 1)
    P[0], n, goal, history = START, 1, None, []
    for _ in range(max_iters):
        x = GOAL if rng.rand() < goal_bias and goal is None else 10.0 * rng.rand(2)
        near = int(np.argmin(np.linalg.norm(P[:n] - x, axis=1)))
        x_new = steer_towards(P[near], x, eps)
        if free_motion(P[near], x_new)[0]:
            d = np.linalg.norm(P[:n] - x_new, axis=1)
            c = cost[near] + d[near]
            if star:
                ball = np.nonzero(d < min(1.1 * np.sqrt(3 * MU / np.pi * np.log(n) / n), eps))[0]
                ball = ball[free_motion(x_new, P[ball])]
                via = cost[ball] + d[ball]
                if len(ball) and via.min() < c:                # the cheapest parent in the ball, not the nearest node
                    near, c = ball[via.argmin()], via.min()
                for j in ball[c + d[ball] < cost[ball]]:       # rewire: node j is cheaper through the new node
                    change, parent[j], todo = c + d[j] - cost[j], n, [j]
                    while todo:                                # the saving goes to j and to all nodes behind j
                        k = todo.pop()
                        cost[k] += change
                        todo.extend(np.nonzero(parent[:n] == k)[0])
            P[n], parent[n], cost[n], goal = x_new, near, c, (n if (x_new == GOAL).all() else goal)
            n += 1
        history.append(parent[:n].copy())                      # the tree after each iteration, for section 2
        if goal is not None and not star:                      # RRT stops at its first path, RRT* goes on
            break
    return {"points": P[:n], "parent": parent[:n], "cost": cost[:n], "goal": goal, "history": history}


@app.function
def path_to(points, parent, i):
    """The points from node 0 to node i and the length of this way. Without a way: no points, length inf."""
    way = [i]
    while way[-1] is not None and parent[way[-1]] >= 0:
        way.append(parent[way[-1]])
    way = points[way[::-1]] if way[-1] == 0 else points[:0]
    return way, float(np.linalg.norm(np.diff(way, axis=0), axis=1).sum()) if len(way) else np.inf


@app.function
def roadmap(P, r):
    """An edge for each pair of nodes nearer than r with a free segment, then Dijkstra from node 0."""
    # from third_party/pora-exercises/ch04/prm_star.ipynb, PRMStar.solve and dijkstra: the heap became a scan of an array
    D = np.linalg.norm(P[:, None] - P, axis=2)
    i, j = np.nonzero(np.triu(D < r, 1))
    free = free_motion(P[i], P[j])
    i, j = i[free], j[free]
    W = np.full_like(D, np.inf)
    W[i, j] = W[j, i] = D[i, j]
    cost, parent, done = np.full(len(P), np.inf), np.full(len(P), -1), np.zeros(len(P), bool)
    cost[0] = 0.0
    for _ in P:
        k = int(np.argmin(np.where(done, np.inf, cost)))
        done[k] = True
        better = cost[k] + W[k] < cost
        cost[better], parent[better] = cost[k] + W[k][better], k
    return {"points": P, "edges": (i, j), "radius": r, "W": W, "parent": parent, "cost": cost}


@app.function
def prm_star(max_nodes, eta, seed):
    # from third_party/pora-exercises/ch04/prm_star.ipynb, PRMStar.solve: node 0 is the start, node 1 the goal
    x = 10.0 * np.random.RandomState(seed).rand(max_nodes, 2)
    to_box = np.linalg.norm(np.maximum(0.0, np.maximum(BOXES[:, :2] - x[:, None], x[:, None] - BOXES[:, 2:])), axis=2)
    P = np.vstack([START, GOAL, x[(to_box >= 0.1).all(1)]])    # a sample nearer than 0.1 to a box is dropped
    return roadmap(P, eta * np.sqrt(2 * MU / np.pi * np.log(len(P)) / len(P)))


@app.function
def test_steer_and_free_motion():
    assert np.allclose(steer_towards(np.array([1.0, 2.0]), np.array([4.0, 6.0]), 1.0), [1.6, 2.8])   # a 3-4-5 triangle
    assert steer_towards(START, GOAL, 20.0) is GOAL   # a near target comes back as itself, so `==` finds the goal
    a, b = 10 * np.random.default_rng(0).random((2, 1000, 2))   # second way: 2000 points on each segment against the boxes
    on = a[:, None, None] + np.linspace(0, 1, 2000)[:, None, None] * (b - a)[:, None, None]
    hit = ((on >= BOXES[:, :2]) & (on <= BOXES[:, 2:])).all(3).any((1, 2))
    assert (free_motion(a, b) == ~hit).all() and not free_motion(START, GOAL)[0]


@app.function
def test_tree():
    first, tree = rrt(1.0, 500, SEED), rrt(1.0, 500, SEED, star=True)
    for run in (first, tree):   # edges are short and free; the stored cost of a node is the length of its branch
        P, parent = run["points"], run["parent"]
        assert np.linalg.norm(P[1:] - P[parent[1:]], axis=1).max() <= 1.0 + 1e-12 and free_motion(P[1:], P[parent[1:]]).all()
        assert np.allclose([path_to(P, parent, i)[1] for i in range(len(P))], run["cost"]) and run["cost"][run["goal"]] > FLOOR
    # Section 2: the same nodes until RRT stops. Then the RRT* path never gets longer, and 500 samples beat the first path.
    assert np.allclose(first["points"], P[:len(first["points"])])
    lengths = [path_to(P[:len(h)], h, tree["goal"])[1] for h in tree["history"][len(first["history"]) - 1:]]
    assert (np.diff(lengths) <= 1e-9).all() and lengths[-1] < lengths[0] - 1.0
    # Section 1, 20 seeds: a longer step needs fewer nodes, and the path length does not follow the step.
    nodes, length = np.mean([[(len(r["points"]), r["cost"][r["goal"]]) for r in (rrt(0.5, 500, s), rrt(2.0, 500, s))]
                             for s in range(20)], axis=0).T
    assert nodes[0] > 3 * nodes[1] and abs(length[0] - length[1]) < 0.5 and length.min() > FLOOR + 3


@app.function
def test_roadmap():
    m, wide, wider = (prm_star(100, eta, SEED) for eta in (1.0, 2.0, 3.0))
    cost = np.where(np.arange(len(m["W"])) == 0, 0.0, np.inf)
    for _ in cost:                                             # second way: Bellman-Ford relaxes every edge n times
        cost = np.minimum(cost, (cost[:, None] + m["W"]).min(0))
    assert np.allclose(cost, m["cost"]) and np.isclose(path_to(m["points"], m["parent"], 1)[1], m["cost"][1])
    assert np.isclose(len(m["points"]) * np.pi * wide["radius"] ** 2 / MU, 8 * np.log(len(m["points"])))   # eta = 2
    # A larger constant keeps every edge: the path cannot get longer, but the gain gets small. A small one cuts the roadmap.
    gain, edges = -np.diff([r["cost"][1] for r in (m, wide, wider)]), [len(r["edges"][0]) for r in (m, wide, wider)]
    assert gain[0] > 1.0 > 0.1 > gain[1] >= 0.0 and edges[1] > 2 * edges[0] and edges[2] > 1.5 * edges[1]
    assert np.isinf(prm_star(100, 0.5, SEED)["cost"][1])
    # FLOOR, second way: a shortest path bends only at box corners. Corners moved out by 1e-6 keep their edges free.
    out = CORNERS + 1e-6 * np.sign(CORNERS - CORNERS.mean(1, keepdims=True))
    assert abs(roadmap(np.vstack([START, GOAL, out.reshape(-1, 2)]), np.inf)["cost"][1] - FLOOR) < 1e-4


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    def number(latex, note, **parameter):
        return mo.ui.anywidget(TangleLatex(latex=latex, parameters={"v": parameter}, notes={"v": note}, theme="light"))

    def scene(points, edges, path, other=()):
        xy = lambda rows: [{"x": float(p[0]), "y": float(p[1])} for p in rows]
        link = lambda a, b: [dict(zip(("x1", "y1", "x2", "y2"), map(float, (*p, *q)))) for p, q in zip(a, b)]
        return ObservablePlot(
            """Plot.plot({
            width, height, aspectRatio: 1, style: { fontSize: "15px" }, x: { domain: [0, 10], ticks: 5 }, y: { domain: [0, 10], ticks: 5 },
            marks: [
                Plot.rect(boxes, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", fill: "#c9c9c9" }),
                Plot.link(edges, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 2, opacity: 0.5 }),
                Plot.dot(points, { x: "x", y: "y", r: 3, fill: "#147a68" }),
                Plot.line(other, { x: "x", y: "y", stroke: "#666666", strokeWidth: 3, strokeDasharray: "7,7" }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 4.5 }),
                Plot.dot(ends, { x: "x", y: "y", r: 10, symbol: (d, i) => i, fill: "#222222" }),
            ] })""",
            variables={"boxes": link(BOXES[:, :2], BOXES[:, 2:]), "points": xy(points), "edges": link(*edges),
                       "path": xy(path), "other": xy(other), "ends": xy([START, GOAL])}, width=560, height=560)

    told = lambda length: f"The path is **{length:.2f}** long." if np.isfinite(length) else "**No path.**"
    return mo, number, scene, told


@app.cell(hide_code=True)
def _(mo, number):
    step = number(r"q_{new} = q_{near} + \note{v}{\tangle{v}} \cdot \frac{q_{rand} - q_{near}}{\lVert q_{rand} - q_{near} \rVert}",
                  "the longest step", value=1.0, min_value=0.3, max_value=3.0, step=0.1, digits=1, color="#6f5cbd")
    mo.vstack([mo.md(r"""
    # Sampling-based planning: RRT, RRT\* and PRM\*

    A point robot must go from the dot to the cross. Two of the four boxes block the straight line.
    The planners of this chapter do not compute the shape of the free space.
    They draw random points and test whether a straight segment touches a box.
    [Chapter 13](13_path_planning.py) searches a grid. This chapter uses no grid.
    The task is an exercise in chapter 4 of the book *Principles of Robot Autonomy*.
    The book gives the code of RRT\* and PRM\*. The RRT code is our solution of the exercise.
    The file is [`third_party/pora-exercises/ch04/exercises/rrt.py`](https://github.com/StanfordASL/pora-exercises/blob/main/ch04/exercises/rrt.py), with its notebook beside it.

    ## 1. RRT: one step toward a random point

    RRT (rapidly-exploring random tree) grows a tree from the start. Each iteration draws a random point $q_{rand}$
    and finds the nearest tree node $q_{near}$. The new node $q_{new}$ lies one step from $q_{near}$ toward $q_{rand}$.
    A nearer $q_{rand}$ is the new node itself. The planner drops a step that touches a box.
    With probability 0.05 the random point is the goal. RRT stops when a node reaches it.
    The formula is `steer_towards` in the exercise. The book gives this step in words (Section 4.4.2, step 3).

    Before you drag: which number falls when the step grows, the node count or the path length?
    """), step])
    return (step,)


@app.cell(hide_code=True)
def _(mo, scene, step, told):
    _run = rrt(step.values["v"], 500, SEED)
    _P, _parent = _run["points"], _run["parent"]
    _way, _length = path_to(_P, _parent, _run["goal"])
    mo.vstack([scene(_P, (_P[1:], _P[_parent[1:]]), _way),
               mo.md(f"The tree has **{len(_P)} nodes**. {told(_length)} No path on this map is shorter than {FLOOR:.2f}."),
               mo.accordion({"Answer": mo.md(r"""
    On average the node count falls: a long step crosses the map with few nodes. The path length jumps up and down.
    `test_tree` compares the steps 0.5 and 2.0 on 20 seeds. The mean node count falls to less than a third.
    The mean path length changes by less than 0.5. Random points made the path, so it zigzags.
    """)})])
    return


@app.cell(hide_code=True)
def _(mo, number):
    samples = number(r"\note{v}{\tangle{v}} \text{ samples:}\quad c(q) \leftarrow \min\big(c(q),\ c(q_{new}) + \|q - q_{new}\|\big)",
                     "iterations of the loop", value=80, min_value=80, max_value=500, step=10, digits=0, color="#147a68")
    first, tree = rrt(1.0, 500, SEED), rrt(1.0, 500, SEED, star=True)   # one run each; a drag reads the stored parents
    mo.vstack([mo.md(r"""
    ## 2. RRT\*: more samples, a shorter path

    RRT keeps its first path. RRT\* does not stop at the goal, and each new node does two more things.
    It takes the cheapest parent among the near nodes, which is not always the nearest node.
    Then each near node $q$ takes the new node as its parent, if that makes $q$ cheaper. This step is the rewiring.
    $c(q)$ is the length of the branch from the start to $q$. The rule is the rewiring loop of `RRT.solve_optimal`.
    Both planners get the same random points here. The dashed line is the RRT path.

    Before you drag: where is the RRT\* path after 500 samples, near the dashed path or near the shortest one?
    """), samples])
    return first, samples, tree


@app.cell(hide_code=True)
def _(first, mo, samples, scene, told, tree):
    _parent = tree["history"][int(samples.values["v"]) - 1]
    _P = tree["points"][:len(_parent)]
    _way, _length = path_to(_P, _parent, tree["goal"])
    _old, _old_length = path_to(first["points"], first["parent"], first["goal"])
    mo.vstack([scene(_P, (_P[1:], _P[_parent[1:]]), _way, _old),
               mo.md(f"{told(_length)} RRT stopped after {len(first['history'])} samples with a path of {_old_length:.2f}."),
               mo.accordion({"Answer": mo.md(rf"""
    Near the shortest one: {tree['cost'][tree['goal']]:.2f} after 500 samples, and no path is shorter than {FLOOR:.2f}.
    Both trees hold the same nodes until RRT stops. RRT\* then goes on, and each new node can rewire its neighbors.
    So the path never gets longer, and here it gets much shorter than the RRT path.
    """)})])
    return


@app.cell(hide_code=True)
def _(mo, number):
    scale = number(r"r = \note{v}{\tangle{v}} \cdot \sqrt{\frac{2 \mu}{\pi} \cdot \frac{\log N}{N}}",
                   "the constant η", value=1.0, min_value=0.3, max_value=3.0, step=0.1, digits=1, color="#a23b78")
    mo.vstack([mo.md(r"""
    ## 3. PRM\*: a roadmap and its radius

    PRM\* (probabilistic roadmap) draws all samples first and drops each sample nearer than 0.1 to a box.
    An edge joins two samples nearer than $r$, if the segment is free. Dijkstra's algorithm finds the shortest path there.
    $N$ counts the nodes with start and goal, and $\mu$ is the free area. More nodes give a smaller radius.
    The formula is in `PRMStar.solve` of [`third_party/pora-exercises/ch04/prm_star.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch04/prm_star.ipynb).
    Section 4.4.3 of the book gives its form: $r(n) \geq \gamma \, (\log n / n)^{1/d}$.
    The notebook sets the constant $\eta$ to 1 and draws 100 samples in its first run. So does this plot.

    Before you drag: what happens to the path when the constant falls to 0.5?
    """), scale])
    return (scale,)


@app.cell(hide_code=True)
def _(mo, scale, scene, told):
    _m = prm_star(100, scale.values["v"], SEED)
    _P, (_i, _j) = _m["points"], _m["edges"]
    # The two costs in the answer: stored outputs of cells 4 and 6 of third_party/pora-exercises/ch04/prm_star.ipynb, runs without seed.
    mo.vstack([scene(_P, (_P[_i], _P[_j]), path_to(_P, _m["parent"], 1)[0]),
               mo.md(f"$N$ = {len(_P)} nodes, $r$ = {_m['radius']:.2f}, **{len(_i)} edges**. {told(_m['cost'][1])}"),
               mo.accordion({"Answer": mo.md(r"""
    The roadmap falls into pieces, and the path is gone. A larger constant keeps every edge, so the path cannot get longer.
    But the gain gets small while the edges multiply, and each pair inside the radius costs one collision check.
    Section 4.4.3 of the book names both sides: a sparse graph misses good paths, a dense graph costs much computation.
    The radius shrinks with $N$ to stay between the two. The formula gives $N \pi r^2 / \mu = 2 \eta^2 \log N$.
    So a disc of radius $r$ holds about $2 \eta^2 \log N$ nodes, if no box or border cuts it.
    The notebook drew 100 samples and then 1000. Its stored run shows the path costs 13.203 and 12.321.
    """)})])
    return


if __name__ == "__main__":
    app.run()
