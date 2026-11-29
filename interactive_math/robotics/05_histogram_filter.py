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
def corridor():
    """The corridor of this notebook: 20 cells as in Freiburg sheet 06, and three doors of two cells each."""
    n = 20
    door = np.zeros(n, dtype=bool)
    door[[2, 3, 7, 8, 16, 17]] = True
    return n, door


@app.function
def motion_matrix(n, p_stay, p_two, direction=1, ring=False):
    """P[x, x'] = p(x | u, x'): one move of `direction` goes 0, 1 or 2 cells with p_stay, 1 - p_stay - p_two, p_two.

    Corridor (ring=False): the end wall stops the robot, a move past the end ends in the end cell (sheet 06, Ex 1).
    Ring (ring=True): the last cell connects to the first one. Each column sums to 1.
    """
    probs = (p_stay, 1.0 - p_stay - p_two, p_two)
    P = np.zeros((n, n))
    for x_prev in range(n):
        for steps, p in enumerate(probs):
            x = x_prev + direction * steps
            P[x % n if ring else min(max(x, 0), n - 1), x_prev] += p
    return P


@app.function
def predict(bel, p_stay, p_two, direction=1, ring=False):
    """Prediction step: bel_bar(x) = sum over x' of p(x | u, x') bel(x')."""
    bel = np.asarray(bel, dtype=float)
    return motion_matrix(bel.size, p_stay, p_two, direction, ring) @ bel


@app.function
def predict_k_times(x0, k, p_stay, p_two, n=20):
    """Beliefs after 0, 1, ..., k forward moves in the corridor, from a sure start in cell x0. Shape (k + 1, n)."""
    bel = np.zeros(n)
    bel[int(x0)] = 1.0
    out = [bel]
    for _ in range(int(k)):
        bel = predict(bel, p_stay, p_two)
        out.append(bel)
    return np.array(out)


@app.function
def step_moments(p_stay, p_two):
    """Mean and variance of one move in cells: 0, 1 or 2 cells with p_stay, 1 - p_stay - p_two, p_two."""
    p_one = 1.0 - p_stay - p_two
    mean = p_one + 2.0 * p_two
    return mean, p_one + 4.0 * p_two - mean**2


@app.function
def free_moments(x0, k, p_stay, p_two):
    """Mean and variance after k moves from cell x0 while no move reaches the end wall: independent moves add up."""
    mean, var = step_moments(p_stay, p_two)
    return x0 + k * mean, k * var


@app.function
def reaches_wall(x0, k, p_stay, p_two, n=20):
    """True if some sequence of k forward moves from cell x0 tries to pass the last cell."""
    longest = 2 if p_two > 0 else (1 if 1.0 - p_stay - p_two > 0 else 0)
    return x0 + k * longest > n - 1


@app.function
def belief_moments(bel):
    """Mean and variance of a belief over the cells 0, 1, ..., n - 1."""
    bel = np.asarray(bel, dtype=float)
    cells = np.arange(bel.size)
    mean = float(cells @ bel)
    return mean, float((cells - mean) ** 2 @ bel)


@app.function
def likelihood(z, door, hit, false_alarm):
    """p(z | x) for each cell: a door cell reads z = 1 with the hit rate, a wall cell with the false-alarm rate."""
    p_one = np.where(door, hit, false_alarm)
    return p_one if int(z) == 1 else 1.0 - p_one


@app.function
def update(bel_bar, lik):
    """Update step: bel(x) = eta p(z | x) bel_bar(x), eta = 1 / sum_x p(z | x) bel_bar(x). Returns (bel, eta)."""
    weighted = np.asarray(lik, dtype=float) * np.asarray(bel_bar, dtype=float)
    eta = 1.0 / float(weighted.sum())
    return eta * weighted, eta


@app.function
def two_hypotheses_prior(n=20):
    """Prior of section 2: half the belief starts in cell 1, half in cell 10. Two moves blur both halves."""
    bel = np.zeros(n)
    bel[[1, 10]] = 0.5
    for _ in range(2):
        bel = predict(bel, 0.25, 0.25)
    return bel


@app.function
def loop_model():
    """Fixed numbers of section 3: the slip probabilities of each move and the hit rate of the door sensor."""
    return {"p_stay": 0.1, "p_two": 0.1, "hit": 0.9}


@app.function
def simulate_robot(start, steps, false_alarm, seed=2):
    """True cells x_0 ... x_T and door readings z_1 ... z_T of a robot on the ring. Seeded, at most 40 steps.

    The random numbers do not depend on the parameters, so a drag changes only what it must change.
    """
    n, door = corridor()
    m = loop_model()
    u = np.random.default_rng(seed).random((40, 2))
    x, cells, readings = int(start), [int(start)], []
    for t in range(int(steps)):
        step = 0 if u[t, 0] < m["p_stay"] else (1 if u[t, 0] < 1.0 - m["p_two"] else 2)
        x = (x + step) % n
        cells.append(x)
        readings.append(int(u[t, 1] < (m["hit"] if door[x] else false_alarm)))
    return np.array(cells), np.array(readings, dtype=int)


@app.function
def run_filter(prior, readings, p_stay, p_two, hit, false_alarm, door, ring=False):
    """Histogram filter: for each reading one prediction step, then one update step. Returns (beliefs, etas)."""
    bel = np.asarray(prior, dtype=float)
    beliefs, etas = [bel], []
    for z in readings:
        bel, eta = update(predict(bel, p_stay, p_two, ring=ring), likelihood(z, door, hit, false_alarm))
        beliefs.append(bel)
        etas.append(eta)
    return np.array(beliefs), np.array(etas)


@app.function
def effective_cells(bel):
    """Effective number of cells 1 / sum_x bel(x)^2: n for a flat belief over n cells, 1 for a sure belief."""
    bel = np.asarray(bel, dtype=float)
    return 1.0 / float(np.sum(bel**2))


@app.function
def near_truth(bel, cell, radius=2):
    """Belief within `radius` cells of `cell` on the ring."""
    n = len(bel)
    return float(sum(bel[(cell + d) % n] for d in range(-radius, radius + 1)))


@app.function
def teach_back_case():
    """Teach-back question: two hypotheses in a corridor of 10 cells, one move without slip, one door reading."""
    n, start, prior, door_cell, hit, false_alarm = 10, (3, 6), 0.5, 4, 0.9, 0.1
    door = np.zeros(n, dtype=bool)
    door[door_cell] = True
    bel = np.zeros(n)
    bel[list(start)] = prior
    bel_bar = predict(bel, 0.0, 0.0)
    lik = likelihood(1, door, hit, false_alarm)
    post, eta = update(bel_bar, lik)
    to = tuple(int(c) for c in np.flatnonzero(bel_bar))
    return {"from": start, "to": to, "prior": prior, "door": door_cell, "hit": hit, "false_alarm": false_alarm,
            "weighted": tuple(float(lik[c] * bel_bar[c]) for c in to), "pz": 1.0 / eta, "eta": eta,
            "post": tuple(float(post[c]) for c in to)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the prediction step of the histogram filter. What does it do to the belief?",
         "bel_bar(x) = sum over x' of p(x | u, x') bel(x'). It shifts the belief by the move and blurs it. The sum stays 1."),
        ("Write the update step. What is eta?",
         "bel(x) = eta p(z | x) bel_bar(x). eta = 1 / sum_x p(z | x) bel_bar(x) = 1 / p(z). It rescales the sum to 1."),
        ("Away from the end wall, how do the mean and the variance of the belief change over k moves?",
         "Mean: x0 + k E[S]. Variance: k Var[S]. Independent move lengths S add their means and their variances."),
        ("When does a reading leave the belief unchanged?",
         "When p(z | x) is the same in every cell: for example a door sensor with hit rate equal to false-alarm rate."),
        ("Why can a histogram filter hold two hypotheses at once, and a Kalman filter not?",
         "The histogram stores one probability per cell, so any shape fits, also two peaks. A Gaussian has one peak."),
        ("What does the end wall of sheet 06 do to the belief?",
         "A move past the last cell ends in the last cell. Belief piles up there, and the free-space mean and variance fail."),
    ]


@app.function
def test_prediction_keeps_the_total_probability():
    rng = np.random.default_rng(0)
    for ring in (False, True):
        for direction in (1, -1):
            for p_stay, p_two in [(0.25, 0.25), (0.0, 0.5), (0.5, 0.0), (0.1, 0.3), (0.0, 0.0)]:
                out = predict(rng.dirichlet(np.ones(20)), p_stay, p_two, direction, ring)
                assert abs(out.sum() - 1.0) < 1e-12 and out.min() >= 0.0


@app.function
def test_prediction_matches_simulated_robots():
    # 200,000 robots start in cell 12, draw 0, 1 or 2 cells for each move and stop at the end wall.
    # A cell frequency misses its probability by sqrt(p (1 - p) / n) <= sqrt(0.25 / n) = 0.0011 (one standard error).
    # With 5 standard errors in each of 20 cells, a correct prediction fails with a probability below 2e-5.
    n, p_stay, p_two, k = 200_000, 0.2, 0.3, 6
    rng = np.random.default_rng(1)
    pos = np.full(n, 12)
    for _ in range(k):
        pos = np.minimum(pos + rng.choice(3, size=n, p=[p_stay, 1.0 - p_stay - p_two, p_two]), 19)
    freq = np.bincount(pos, minlength=20) / n
    assert np.abs(freq - predict_k_times(12, k, p_stay, p_two)[-1]).max() < 5 * math.sqrt(0.25 / n)


@app.function
def test_free_moments_match_all_step_sequences():
    # Brute force: all 3^6 sequences of six move lengths in {0, 1, 2}, each with its probability;
    # the end wall acts after each move.
    p_stay, p_two, k = 0.15, 0.35, 6
    probs = np.array([p_stay, 1.0 - p_stay - p_two, p_two])
    seqs = np.indices((3,) * k).reshape(k, -1).T
    weights = probs[seqs].prod(axis=1)
    for x0 in (2, 15):  # from cell 2 no sequence reaches the end wall (2 + 2 * 6 <= 19); from cell 15 many do
        pos = np.full(len(seqs), x0)
        for j in range(k):
            pos = np.minimum(pos + seqs[:, j], 19)
        assert np.array_equal(pos, np.minimum(x0 + seqs.sum(axis=1), 19))  # forward steps: clip once at the end
        bel = predict_k_times(x0, k, p_stay, p_two)[-1]
        assert np.allclose(np.bincount(pos, weights=weights, minlength=20), bel, rtol=0.0, atol=1e-12)
        mean = float(weights @ pos)
        var = float(weights @ (pos - mean) ** 2)
        assert np.allclose(belief_moments(bel), (mean, var), rtol=0.0, atol=1e-12)
        free_mean, free_var = free_moments(x0, k, p_stay, p_two)
        if reaches_wall(x0, k, p_stay, p_two):
            assert x0 == 15 and var < free_var  # the end wall squeezes the belief
        else:
            assert x0 == 2 and abs(mean - free_mean) < 1e-12 and abs(var - free_var) < 1e-12


@app.function
def test_sheet06_final_belief():
    # mobile_robotics/sheet06_discrete_pf/tests/test_sheet06.py: 9 forward and then 3 backward moves from cell 9 of 20
    # put the largest belief in cell 15, with 0.2050225735. The official solution notebook of the course agrees.
    bel = np.zeros(20)
    bel[9] = 1.0
    for direction in (1,) * 9 + (-1,) * 3:
        bel = predict(bel, 0.25, 0.25, direction)
    assert int(np.argmax(bel)) == 15 and abs(bel[15] - 0.2050225735) < 1e-9


@app.function
def test_update_matches_rejection_sampling():
    # Draw cells from the prior and a reading for each cell. By Bayes rule the draws with reading z follow bel,
    # and their share is p(z) = 1 / eta (0.319 here, so about 127,000 of 400,000 draws stay).
    # A frequency misses by at most sqrt(0.25 / count) (one standard error). With 5 standard errors in 21 checks,
    # a correct update fails with a probability below 2e-5.
    n, door = corridor()
    prior = two_hypotheses_prior(n)
    hit, false_alarm, z, draws = 0.8, 0.1, 1, 400_000
    rng = np.random.default_rng(2)
    cells = rng.choice(n, size=draws, p=prior)
    readings = (rng.random(draws) < np.where(door[cells], hit, false_alarm)).astype(int)
    kept = cells[readings == z]
    post, eta = update(prior, likelihood(z, door, hit, false_alarm))
    assert abs(kept.size / draws - 1.0 / eta) < 5 * math.sqrt(0.25 / draws)
    freq = np.bincount(kept, minlength=n) / kept.size
    assert np.abs(freq - post).max() < 5 * math.sqrt(0.25 / kept.size)


@app.function
def test_equal_rates_make_the_reading_useless():
    n, door = corridor()
    prior = two_hypotheses_prior(n)
    for z, p_z in ((1, 0.3), (0, 0.7)):
        post, eta = update(prior, likelihood(z, door, 0.3, 0.3))
        assert np.allclose(post, prior, rtol=0.0, atol=1e-15) and abs(eta - 1.0 / p_z) < 1e-12


@app.function
def test_two_readings_commute():
    n, door = corridor()
    prior = two_hypotheses_prior(n)
    a, b = likelihood(1, door, 0.8, 0.1), likelihood(0, door, 0.6, 0.3)
    ab = update(update(prior, a)[0], b)[0]
    ba = update(update(prior, b)[0], a)[0]
    assert np.allclose(ab, ba, rtol=0.0, atol=1e-15)
    assert np.allclose(ab, update(prior, a * b)[0], rtol=0.0, atol=1e-15)


@app.function
def test_filter_equals_the_sum_over_all_paths():
    # Brute force on 6 cells and 4 steps: all 6^5 = 7,776 paths x_0 ... x_4, each with the weight
    # bel_0(x_0) prod_t p(x_t | u, x_{t-1}) p(z_t | x_t). The move probability comes from the rule, not from motion_matrix.
    n, readings = 6, (1, 0, 0, 1)
    door = np.array([False, True, False, False, True, True])
    p_stay, p_two, hit, false_alarm = 0.2, 0.3, 0.7, 0.2
    probs = (p_stay, 1.0 - p_stay - p_two, p_two)

    def move(x, x_prev, ring):
        if ring:
            return sum(p for s, p in enumerate(probs) if (x_prev + s) % n == x)
        if x == n - 1:
            return sum(p for s, p in enumerate(probs) if x_prev + s >= n - 1)
        return probs[x - x_prev] if 0 <= x - x_prev <= 2 else 0.0

    def read(z, x):
        p_one = hit if door[x] else false_alarm
        return p_one if z == 1 else 1.0 - p_one

    paths = np.indices((n,) * (len(readings) + 1)).reshape(len(readings) + 1, -1).T
    for ring in (False, True):
        joint = np.zeros(n)
        for path in paths:
            w = 1.0 / n
            for t, z in enumerate(readings, start=1):
                w *= move(path[t], path[t - 1], ring) * read(z, path[t])
            joint[path[-1]] += w
        beliefs, etas = run_filter(np.full(n, 1.0 / n), readings, p_stay, p_two, hit, false_alarm, door, ring)
        assert np.allclose(beliefs[-1], joint / joint.sum(), rtol=0.0, atol=1e-12)
        # The normalizers multiply to the probability of all readings: prod_t 1 / eta_t = p(z_1, ..., z_T).
        assert abs(np.prod(1.0 / etas) - joint.sum()) < 1e-12


@app.function
def test_effective_cells_of_flat_beliefs():
    # A flat belief over m cells has 1 / sum (1/m)^2 = m effective cells; a 0.9 / 0.1 split has 1 / 0.82.
    for m in range(1, 21):
        bel = np.zeros(20)
        bel[:m] = 1.0 / m
        assert abs(effective_cells(bel) - m) < 1e-9
    assert abs(effective_cells([0.9, 0.1]) - 1.0 / 0.82) < 1e-12


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _n, _door = corridor()
    mo.md(rf"""
    # The histogram (discrete Bayes) filter

    A robot in a corridor of {_n} cells does not know its cell. It keeps one probability for each cell: a histogram.
    This histogram is its belief. Each move shifts and blurs the belief. Each sensor reading reweights it.
    In this notebook you drive both steps.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | Discrete filter and particle filter, Freiburg sheet 06 | [`mobile_robotics/sheet06_discrete_pf/`](../../mobile_robotics/sheet06_discrete_pf/) |
    | Your scaffold: `transition_matrix`, `predict`, `run_discrete_filter` | [`exercise.py`](../../mobile_robotics/sheet06_discrete_pf/exercise.py) |
    | Our solution of the same functions | [`solution.py`](../../mobile_robotics/sheet06_discrete_pf/solution.py) |
    | Tests, with a check against simulated robots | [`tests/test_sheet06.py`](../../mobile_robotics/sheet06_discrete_pf/tests/test_sheet06.py) |

    | Symbol | Meaning |
    |:---|:---|
    | $bel(x)$ | belief: the probability that the robot is in cell $x$ |
    | $\overline{{bel}}(x)$ | predicted belief: the belief after a move, before the next reading |
    | $u$ | move: the command "one cell forward" |
    | $z$ | reading of the door sensor: $1$ for "door", $0$ for "no door" |
    | $\eta$ | normalizer: it rescales the belief to a sum of $1$ |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The prediction step: a move shifts and blurs the belief

    The robot gets the move $u$: one cell forward. The wheels slip.
    The robot stays with probability $p_0$, moves one cell with $p_1 = 1 - p_0 - p_2$, or two cells with $p_2$.
    The predicted belief of cell $x$ collects the belief of every cell $x'$ that can reach $x$:

    $$\overline{bel}(x) = \sum_{x'} p(x \mid u, x')\, bel(x')$$

    Only the cells $x$, $x-1$ and $x-2$ can reach $x$, so the sum has one term for each of them.
    An end wall closes the corridor. A move past the last cell ends in the last cell, as in sheet 06.
    So the last line of the formula below holds in every cell except the last one.
    The last cell also keeps the moves that would pass the end wall.
    Sources: Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), Table 4.1; deck `08-discrete`, pages 4 and 7.

    The plot applies the formula once for each move. Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    motion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"bel_0(\note{start}{\tangle{x0}}) &= 1,\quad \note{moves}{\tangle{k}}\ \text{moves} \\"
                r"\overline{bel}(x) &= \sum_{x'} p(x \mid u, x')\, bel(x') \\"
                r"&= \note{stay}{\tangle{p0}}\, bel(x) + p_1\, bel(x{-}1) + \note{two}{\tangle{p2}}\, bel(x{-}2)"
                r"\end{aligned}"
            ),
            parameters={
                "x0": {"value": 3, "min_value": 0, "max_value": 19, "step": 1, "digits": 0, "color": STATE},
                "k": {"value": 4, "min_value": 1, "max_value": 12, "step": 1, "digits": 0, "color": MODEL},
                "p0": {"value": 0.25, "min_value": 0, "max_value": 0.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "p2": {"value": 0.25, "min_value": 0, "max_value": 0.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "start": "start cell: the robot is sure",
                "moves": "number of forward moves",
                "stay": "slip: the robot stays put",
                "two": "slip: the robot moves two cells",
            },
            theme="light",
        )
    )
    return (motion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion):
    _v, _v0 = motion.values, motion.committed_values
    _n = corridor()[0]
    _x0, _k, _p0, _p2 = int(_v["x0"]), int(_v["k"]), _v["p0"], _v["p2"]
    _bel = predict_k_times(_x0, _k, _p0, _p2, _n)[-1]
    _before = predict_k_times(int(_v0["x0"]), int(_v0["k"]), _v0["p0"], _v0["p2"], _n)[-1]
    _mean, _var = belief_moments(_bel)
    _step_mean, _step_var = step_moments(_p0, _p2)
    _free_mean, _free_var = free_moments(_x0, _k, _p0, _p2)
    motion_stats = {
        "p1": 1.0 - _p0 - _p2, "mean": _mean, "var": _var, "step_mean": _step_mean, "step_var": _step_var,
        "free_mean": _free_mean, "free_var": _free_var, "total": float(_bel.sum()), "wall": float(_bel[-1]),
        "hits_wall": reaches_wall(_x0, _k, _p0, _p2, _n),
    }
    motion_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginRight: 44,
            x: { domain: [-0.5, n - 0.5], label: "cell", ticks: d3.range(0, n) },
            y: { grid: true, label: "belief" },
            marks: [
                Plot.rect(bars, { x1: "x1", x2: "x2", y1: 0, y2: "p", fill: "#246bce" }),
                Plot.ruleY([0]),
                Plot.line(old, { x: "cell", y: "p", curve: "step", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.ruleX([mean], { stroke: "#222222", strokeWidth: 1.5, strokeDasharray: "3,3" }),
                Plot.ruleX([n - 0.5], { stroke: "#444444", strokeWidth: 3 }),
                Plot.text(["end\\nwall"], { x: n - 0.5, frameAnchor: "top", textAnchor: "start", lineAnchor: "top", dx: 6, dy: 2, fill: "#444444" }),
            ],
        })
        """,
        variables={
            "bars": [{"x1": i - 0.4, "x2": i + 0.4, "p": float(p)} for i, p in enumerate(_bel)],
            "old": [{"cell": i, "p": float(p)} for i, p in enumerate(_before)],
            "mean": _mean,
            "n": _n,
        },
        width=720,
        height=300,
    )
    _s = motion_stats
    _wall = (
        f"The last cell holds {_s['wall'] * 100:.1f} % of the belief: the end wall stops every move that would pass it. "
        "So the free-space formulas do not hold here."
        if _s["hits_wall"]
        else "No sequence of moves reaches the end wall, so the free-space formulas hold exactly."
    )
    mo.vstack(
        [
            motion,
            motion_plot,
            mo.md(
                rf"""
                After {_k} moves the belief has mean ${_s["mean"]:.2f}$ and variance ${_s["var"]:.3f}$ cells².
                One move has $p_1 = {_s["p1"]:.2f}$. Its length $S$ has mean $E[S] = {_s["step_mean"]:.2f}$ and variance $\operatorname{{Var}}[S] = {_s["step_var"]:.3f}$.
                In free space, away from the end wall, the mean is $x_0 + k\,E[S] = {_x0} + {_k} \cdot {_s["step_mean"]:.2f} = {_s["free_mean"]:.2f}$.
                The variance is $k \operatorname{{Var}}[S] = {_k} \cdot {_s["step_var"]:.3f} = {_s["free_var"]:.3f}$. {_wall}
                Blue bars: the belief after the last move. Dotted black line: its mean. Dashed gray: the belief before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (motion_stats,)


@app.cell(hide_code=True)
def _(mo, motion, motion_stats):
    _s, _k = motion_stats, int(motion.values["k"])
    _squeeze = (
        "The end wall squeezes the belief into the last cell. Its variance stays at or below the free-space value."
        if _s["hits_wall"]
        else ""
    )
    mo.md(rf"""
    **Analogy.** Picture the belief as sand in a row of buckets. Each move pours every bucket forward.
    Most sand lands one bucket on, some stays, some lands two buckets on. No sand gets lost.

    **Do.** Predict first, then drag to check:

    1. Set $p_0$ and $p_2$ to zero. What shape does the belief have after the moves?
    2. Drag the number of moves from its smallest to its largest value. Does the peak grow or shrink?
    3. Drag the start cell towards the end wall. Where does the belief pile up?

    **Observe.** The belief sums to ${_s["total"]:.3f}$: a move never creates or destroys belief.
    In free space each move adds ${_s["step_var"]:.3f}$ cells² of variance, so {_k} moves add ${_s["free_var"]:.3f}$.
    The histogram shows ${_s["var"]:.3f}$. {_squeeze}
    Without slip, $\operatorname{{Var}}[S]$ is zero and the belief stays one spike.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _n, _door = corridor()
    _doors = ", ".join(str(int(c)) for c in np.flatnonzero(_door))
    mo.md(rf"""
    ## 2. The update step: a reading reweights the belief

    The robot reads its door sensor. The likelihood $p(z \mid x)$ says how well cell $x$ explains the reading $z$.
    The update multiplies the predicted belief of each cell by its likelihood. Then $\eta$ rescales the sum to one:

    $$bel(x) = \eta\, p(z \mid x)\, \overline{{bel}}(x), \qquad \eta = \frac{{1}}{{\sum_x p(z \mid x)\, \overline{{bel}}(x)}}$$

    The doors fill the cells {_doors}. A door cell reads $z = 1$ with the hit rate $h$.
    A wall cell, a cell without a door, reads $z = 1$ with the false-alarm rate $f$.
    The prior below holds two hypotheses. Half the belief sits in the left half of the corridor, half in the right half.
    Sources: Thrun, Burgard and Fox (2005), Table 4.1; deck `05-prob-intro`, pages 14 and 15.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    sensor = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"bel(x) &= \eta\, p(z = \note{zz}{\tangle{z}} \mid x)\, \overline{bel}(x) \\"
                r"p(z{=}1 \mid \text{door}) &= \note{hh}{\tangle{h}},\quad p(z{=}1 \mid \text{wall}) = \note{ff}{\tangle{f}}"
                r"\end{aligned}"
            ),
            parameters={
                "z": {"value": 1, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
                "h": {"value": 0.8, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": WEIGHT},
                "f": {"value": 0.1, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "zz": "1: door seen, 0: no door",
                "hh": "hit rate: a door reads as door",
                "ff": "false alarm: a wall reads as door",
            },
            theme="light",
        )
    )
    return (sensor,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sensor):
    _v, _v0 = sensor.values, sensor.committed_values
    _n, _door = corridor()
    _prior = two_hypotheses_prior(_n)
    _lik = likelihood(_v["z"], _door, _v["h"], _v["f"])
    _post, _eta = update(_prior, _lik)
    _old, _ = update(_prior, likelihood(_v0["z"], _door, _v0["h"], _v0["f"]))
    sensor_stats = {
        "eta": _eta, "pz": 1.0 / _eta, "p_door": float(_lik[_door][0]), "p_wall": float(_lik[~_door][0]),
        "left_prior": float(_prior[: _n // 2].sum()), "left_post": float(_post[: _n // 2].sum()),
    }
    sensor_stats["ratio"] = sensor_stats["p_door"] / sensor_stats["p_wall"]
    _spans = [{"x1": int(c) - 0.5, "x2": int(c) + 0.5} for c in np.flatnonzero(_door)]
    lik_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.5, n - 0.5], label: "cell", ticks: d3.range(0, n, 2) },
            y: { domain: [0, 1], grid: true, label: "likelihood p(z | x)" },
            marks: [
                Plot.rect(doors, { x1: "x1", x2: "x2", y1: 0, y2: 1, fill: "#147a68", fillOpacity: 0.12 }),
                Plot.rect(lik, { x1: "x1", x2: "x2", y1: 0, y2: "p", fill: "#147a68" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "lik": [{"x1": i - 0.35, "x2": i + 0.35, "p": float(p)} for i, p in enumerate(_lik)],
            "doors": _spans,
            "n": _n,
        },
        width=400,
        height=280,
    )
    _rows = [{"x1": i - 0.42, "x2": i + 0.42, "p": float(p), "curve": "prior"} for i, p in enumerate(_prior)]
    _rows_post = [{"x1": i - 0.22, "x2": i + 0.22, "p": float(p), "curve": "updated belief"} for i, p in enumerate(_post)]
    bel_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["prior", "updated belief"], range: ["#9cbce9", "#222222"] },
            x: { domain: [-0.5, n - 0.5], label: "cell", ticks: d3.range(0, n, 2) },
            y: { domain: [0, ymax], grid: true, label: "belief" },
            marks: [
                Plot.rect(doors, { x1: "x1", x2: "x2", y1: 0, y2: ymax, fill: "#147a68", fillOpacity: 0.12 }),
                Plot.rect(prior, { x1: "x1", x2: "x2", y1: 0, y2: "p", fill: "curve" }),
                Plot.rect(post, { x1: "x1", x2: "x2", y1: 0, y2: "p", fill: "curve" }),
                Plot.line(old, { x: "cell", y: "p", curve: "step", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "prior": _rows,
            "post": _rows_post,
            "old": [{"cell": i, "p": float(p)} for i, p in enumerate(_old)],
            "doors": _spans,
            "ymax": 1.08 * float(max(_prior.max(), _post.max(), _old.max())),
            "n": _n,
        },
        width=560,
        height=280,
    )
    _s = sensor_stats
    mo.vstack(
        [
            sensor,
            mo.hstack([lik_plot, bel_plot], justify="start", align="end", gap=1),
            mo.md(
                rf"""
                $p(z) = \sum_x p(z \mid x)\, \overline{{bel}}(x) = {_s["pz"]:.4f}$, so $\eta = 1/p(z) = {_s["eta"]:.3f}$.
                Before the reading the left half held {_s["left_prior"] * 100:.0f} % of the belief. After it, the left half holds {_s["left_post"] * 100:.0f} %.
                Left: the likelihood of each cell (teal). Right: the prior (light blue) and the updated belief (black).
                The shaded cells are doors. Dashed gray: the updated belief before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (sensor_stats,)


@app.cell(hide_code=True)
def _(mo, sensor_stats):
    _s = sensor_stats
    mo.md(rf"""
    **Analogy.** A detective has two suspects and finds a clue. The clue fits one suspect well and the other badly.
    The detective moves trust in proportion to the fit. The total trust stays the same.

    **Do.** Predict first, then drag to check:

    1. Drag $z$ to $0$. Which half of the corridor gains belief?
    2. Make $f$ equal to $h$. What does the update do now?
    3. Set $z$ to $1$ and drag $f$ to its smallest value. What happens to the wall cells?

    **Observe.** A door cell explains the reading with ${_s["p_door"]:.2f}$, a wall cell with ${_s["p_wall"]:.2f}$.
    So the update multiplies the odds door : wall by ${_s["ratio"]:.2f}$. At a ratio of $1$ the update returns the prior.
    The normalizer $\eta = {_s["eta"]:.3f}$ is large when the reading was unlikely.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _n, _ = corridor()
    _m = loop_model()
    mo.md(rf"""
    ## 3. Predict, then update, in a loop: the robot finds its cell

    Now the robot starts without any idea: $bel_0(x) = 1/N$ in all $N = {_n}$ cells.
    At each step it moves one cell forward and reads the door sensor. The filter predicts, then updates:

    $$bel_t(x) = \eta_t\, p(z_t \mid x) \sum_{{x'}} p(x \mid u, x')\, bel_{{t-1}}(x')$$

    Here the corridor closes into a ring: the last cell leads to the first one.
    So no end wall piles up belief, and only the readings can locate the robot.
    The moves slip with $p_0 = {_m["p_stay"]:.2f}$ and $p_2 = {_m["p_two"]:.2f}$. The hit rate is $h = {_m["hit"]:.2f}$.
    A simulated robot obeys the same models. Its random numbers stay fixed, so a drag changes only what it must.
    The effective number of cells, $1/\sum_x bel(x)^2$, counts the cells that the belief covers.
    It is $N$ for the flat start and $1$ for a sure belief.
    Sources: Thrun, Burgard and Fox (2005), Table 2.1; deck `05-prob-intro`, page 35.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\text{true start: cell } \note{ss}{\tangle{s}},\qquad bel_0(x) = 1/N \\"
                r"bel_t(x) = \eta_t\, p(z_t \mid x) \sum_{x'} p(x \mid u, x')\, bel_{t-1}(x') \\"
                r"t = 1, \dots, \note{tt}{\tangle{T}},\qquad p(z{=}1 \mid \text{wall}) = \note{ff}{\tangle{f}}"
                r"\end{gathered}"
            ),
            parameters={
                "s": {"value": 1, "min_value": 0, "max_value": 19, "step": 1, "digits": 0, "color": STATE},
                "T": {"value": 10, "min_value": 1, "max_value": 16, "step": 1, "digits": 0, "color": MODEL},
                "f": {"value": 0.1, "min_value": 0.05, "max_value": 0.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "ss": "where the robot really starts",
                "tt": "number of move-and-read steps",
                "ff": "false alarm: a wall reads as door",
            },
            theme="light",
        )
    )
    return (loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop, mo):
    _v, _v0 = loop.values, loop.committed_values
    _n, _door = corridor()
    _m = loop_model()

    def _run(values):
        cells, readings = simulate_robot(values["s"], values["T"], values["f"])
        beliefs, _ = run_filter(np.full(_n, 1.0 / _n), readings, _m["p_stay"], _m["p_two"], _m["hit"], values["f"],
                                _door, ring=True)
        return cells, readings, beliefs

    _cells, _z, _beliefs = _run(_v)
    _cells0, _z0, _beliefs0 = _run(_v0)
    _T = len(_z)
    _labels = ["doors", "start"] + [f"t={t}  z={int(z)}" for t, z in enumerate(_z, start=1)]
    loop_stats = {
        "T": _T, "true_cell": int(_cells[-1]), "map_cell": int(np.argmax(_beliefs[-1])),
        "p_map": float(_beliefs[-1].max()), "near": near_truth(_beliefs[-1], int(_cells[-1])),
        "eff": effective_cells(_beliefs[-1]), "eff_start": effective_cells(_beliefs[0]),
    }
    heat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 78,
            x: { domain: d3.range(n), label: "cell" },
            y: { domain: labels, label: null },
            color: { type: "sqrt", scheme: "blues", domain: [0, 1], legend: true, label: "belief", marginLeft: 14, width: 300 },
            marks: [
                Plot.cell(grid, { x: "cell", y: "row", fill: "p", inset: 0.5 }),
                Plot.cell(doors, { x: "cell", y: "row", fill: "#147a68", inset: 0.5 }),
                Plot.cell(walls, { x: "cell", y: "row", fill: "#e6e6e6", inset: 0.5 }),
                Plot.dot(truth, { x: "cell", y: "row", r: 4.5, fill: "white", stroke: "#222222", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={
            "grid": [{"cell": i, "row": _labels[t + 1], "p": float(p)} for t, bel in enumerate(_beliefs) for i, p in enumerate(bel)],
            "doors": [{"cell": int(c), "row": "doors"} for c in np.flatnonzero(_door)],
            "walls": [{"cell": int(c), "row": "doors"} for c in np.flatnonzero(~_door)],
            "truth": [{"cell": int(c), "row": _labels[t + 1]} for t, c in enumerate(_cells)],
            "labels": _labels,
            "n": _n,
        },
        width=620,
        height=60 + 24 * (_T + 2),
    )
    eff_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "step t", domain: [0, tmax], ticks: d3.range(0, tmax + 1, 2) },
            y: { domain: [0, n], grid: true, label: "effective cells 1 / Σ bel²" },
            marks: [
                Plot.line(old, { x: "t", y: "e", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.line(now, { x: "t", y: "e", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(now, { x: "t", y: "e", fill: "#b45b1b", r: 3 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "now": [{"t": t, "e": effective_cells(b)} for t, b in enumerate(_beliefs)],
            "old": [{"t": t, "e": effective_cells(b)} for t, b in enumerate(_beliefs0)],
            "tmax": 16,
            "n": _n,
        },
        width=340,
        height=300,
    )
    mo.vstack(
        [
            loop,
            mo.hstack([heat_plot, eff_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left, top row: the doors (teal). Each row below: the belief after step $t$, darker blue for more belief.
                The row label gives the reading $z_t$. White dots: the true cell.
                Right: the effective number of cells of the belief (orange). Dashed gray: the same curve before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (loop_stats,)


@app.cell(hide_code=True)
def _(loop_stats, mo):
    _s = loop_stats
    mo.md(rf"""
    **Analogy.** You wake up on a train and look out of the window. A church fits several towns on the line.
    A few minutes later you pass a bridge. Only one of those towns has a bridge so soon after its church.

    **Do.** Predict first, then drag to check:

    1. Set $T$ to its smallest value. How many peaks does the belief have after one door reading?
    2. Raise $T$ one step at a time. At which step does one peak win?
    3. Drag $f$ to its largest value. Does the robot find its cell sooner or later?

    **Observe.** At the start the belief covers ${_s["eff_start"]:.1f}$ effective cells. After $T = {_s["T"]}$ steps it covers ${_s["eff"]:.1f}$.
    The filter puts {_s["near"] * 100:.0f} % of the belief within two cells of the true cell {_s["true_cell"]}.
    Its most likely cell is {_s["map_cell"]}, with {_s["p_map"] * 100:.0f} %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the prediction step": mo.md(r"""
            Write $d$ for all readings and moves before step $t$, plus the move $u_t$.
            The robot stood in some cell $x'$ before the move. The law of total probability sums over all of them:

            $$p(x_t \mid d) = \sum_{x'} p(x_t \mid x_{t-1} = x', d)\; p(x_{t-1} = x' \mid d).$$

            The Markov assumption: given $x'$ and $u_t$, the older data add nothing about $x_t$.
            So the first factor is $p(x_t \mid u_t, x')$.
            The move $u_t$ comes after $x_{t-1}$ and tells nothing about it. So the second factor is $bel(x')$.
            Together they give the prediction formula of section 1.
            The test `test_prediction_matches_simulated_robots` compares it with simulated robots.
            The test `test_sheet06_final_belief` reproduces the value of the course solution for sheet 06.
            Sources: Thrun, Burgard and Fox (2005), Section 2.4.3; deck `05-prob-intro`, pages 30, 33 and 34.
            """),
            "Derivation: the variance grows with every move": mo.md(r"""
            Away from the end wall, the cell after $k$ moves is $x_k = x_0 + S_1 + \dots + S_k$.
            The move lengths $S_i$ are independent. Each one is $0$, $1$ or $2$ cells with probabilities $p_0$, $p_1$, $p_2$.
            One move has

            $$E[S] = p_1 + 2p_2, \qquad \operatorname{Var}[S] = p_1 + 4p_2 - (p_1 + 2p_2)^2.$$

            Means add. Variances of independent move lengths add too:

            $$E[x_k] = x_0 + k\,E[S], \qquad \operatorname{Var}[x_k] = k \operatorname{Var}[S].$$

            The Kalman prediction of [notebook 06](06_kalman_1d.py) adds its motion noise in the same way.
            Near the end wall the robot ends in $\min(x_k, N-1)$. This clip moves no two values further apart.
            So the variance cannot grow past $k \operatorname{Var}[S]$.
            The test `test_free_moments_match_all_step_sequences` checks all of this against every sequence of move lengths.
            """),
            "Derivation: the update step": mo.md(r"""
            Bayes rule, with the background $d$ of all data before the reading:

            $$p(x \mid z, d) = \frac{p(z \mid x, d)\; p(x \mid d)}{p(z \mid d)}.$$

            The Markov assumption: the reading depends only on the current cell, so $p(z \mid x, d) = p(z \mid x)$.
            The prior $p(x \mid d)$ is the predicted belief $\overline{bel}(x)$.
            The denominator does not depend on $x$. The law of total probability gives
            $p(z \mid d) = \sum_x p(z \mid x)\, \overline{bel}(x) = 1/\eta$.
            The test `test_update_matches_rejection_sampling` draws cells and readings and keeps the draws with the observed reading.
            Sources: Thrun, Burgard and Fox (2005), Table 2.1, line 4; deck `05-prob-intro`, pages 14 and 15.
            """),
            "Derivation: the loop sums over all paths": mo.md(r"""
            Unroll the recursion back to $bel_0$. With $x_T = x$:

            $$bel_T(x) \propto \sum_{x_0, \dots, x_{T-1}} bel_0(x_0) \prod_{t=1}^{T} p(x_t \mid u, x_{t-1})\, p(z_t \mid x_t).$$

            The sum has $N^T$ paths. The filter needs only $T$ predictions and $T$ updates.
            The normalizers multiply to the probability of all readings: $\prod_t 1/\eta_t = p(z_1, \dots, z_T)$.
            The test `test_filter_equals_the_sum_over_all_paths` checks both claims, in a corridor and in a ring.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot believes {_c["prior"] * 100:.0f} % in cell {_c["from"][0]} and {_c["prior"] * 100:.0f} % in cell {_c["from"][1]}.
            It moves one cell forward and never slips. Then it reads a door. Only cell {_c["door"]} has a door.
            The sensor has $h = {_c["hit"]:.1f}$ and $f = {_c["false_alarm"]:.1f}$.
            What is the new belief, and what is $\eta$? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The move shifts both hypotheses: {_c["prior"] * 100:.0f} % in cell {_c["to"][0]}, {_c["prior"] * 100:.0f} % in cell {_c["to"][1]}.
                    Cell {_c["to"][0]} has the door, so its weight is $h \cdot {_c["prior"]:.1f} = {_c["weighted"][0]:.2f}$.
                    Cell {_c["to"][1]} has no door, so its weight is $f \cdot {_c["prior"]:.1f} = {_c["weighted"][1]:.2f}$.
                    The weights sum to $p(z) = {_c["pz"]:.2f}$, so $\eta = {_c["eta"]:.1f}$.
                    The new belief is {_c["post"][0] * 100:.0f} % in cell {_c["to"][0]} and {_c["post"][1] * 100:.0f} % in cell {_c["to"][1]}.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the derivations.
            Then read deck `08-discrete` page 4 and deck `05-prob-intro` pages 30 to 35 of the Freiburg course (private copy).
            Thrun, Burgard and Fox, *Probabilistic Robotics*, covers the same in Sections 2.4 and 4.1.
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
