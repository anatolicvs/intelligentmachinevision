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
def log_odds(p):
    """Log odds l = log(p / (1 - p)) of a probability p in (0, 1). p can be an array.

    Source: Thrun, Burgard and Fox, Probabilistic Robotics (2005), Section 4.2; Freiburg deck 12-occupancy-mapping p29.
    """
    p = np.asarray(p, dtype=float)
    return np.log(p / (1.0 - p))


@app.function
def prob_from_log_odds(l):
    """The inverse of log_odds: p = 1 - 1 / (1 + e^l). Same sources as log_odds."""
    return 1.0 - 1.0 / (1.0 + np.exp(np.asarray(l, dtype=float)))


@app.function
def odds(p):
    """Odds p / (1 - p): how much more likely 'occupied' is than 'free'."""
    p = np.asarray(p, dtype=float)
    return p / (1.0 - p)


@app.function
def slope_dp_dl(l):
    """dp/dl = p (1 - p) at the log odds l: the change of p per unit of log odds."""
    p = prob_from_log_odds(l)
    return p * (1.0 - p)


@app.function
def update_log_odds(l_prev, p_inv, prior):
    """One reading for one cell: l_t = l_{t-1} + inv_sensor(z_t) - l_0.

    inv_sensor(z_t) = log_odds(p(m | z_t)) is the inverse sensor model in log odds, and l_0 = log_odds(prior).
    Source: Thrun et al. (2005), Table 4.2 and Table 9.1; Freiburg deck 12-occupancy-mapping p30 and p31.
    """
    return l_prev + log_odds(p_inv) - log_odds(prior)


@app.function
def corridor():
    """The 1D world of section 2 (ours). Cells of 10 cm cover 0 to 250 cm, and a wall stands at 155 cm.

    A person stands in the beam at 73 to 76 cm for the first 3 readings, then leaves.
    Every later reading is 155 cm plus Gaussian noise with a standard deviation of 3 cm. Seeded.
    """
    rng = np.random.default_rng(1)
    readings = 155.0 + 3.0 * rng.standard_normal(40)
    readings[:3] = (74.0, 76.0, 73.0)
    return {
        "cells": np.arange(0.0, 250.0, 10.0),
        "width": 10.0,
        "wall": 155.0,
        "person": 74.0,
        "person_readings": 3,
        "readings": readings,
        "watch": {"free": 30.0, "person": 70.0, "wall": 150.0, "behind": 200.0},
    }


@app.function
def inverse_sensor_1d(cells, z, width, p_hit, p_pass):
    """p(m_i | z) for the 1D cells [c_i, c_i + width) and one reading z. NaN means: no update.

    pass: the beam crosses the whole cell (c_i + width <= z), so p_pass. hit: the cell holds the end point z, so p_hit.
    Cells behind the end point get no update. Shape of the laser model of deck 12 p44; a 1D version of
    scan_cells in mobile_robotics/sheet08_mapping/solution.py.
    """
    c = np.asarray(cells, dtype=float)
    p = np.full(c.shape, np.nan)
    p[(c <= z) & (z < c + width)] = p_hit
    p[c + width <= z] = p_pass
    return p


@app.function
def map_corridor(cells, readings, width, p_hit, p_pass, prior):
    """Log odds of every cell after each reading, shape (len(readings) + 1, len(cells)). Row 0 holds l_0.

    Each reading updates the cells in its beam with update_log_odds. All other cells keep their value (deck 12 p31).
    """
    l = np.full(len(cells), float(log_odds(prior)))
    rows = [l]
    for z in readings:
        p = inverse_sensor_1d(cells, z, width, p_hit, p_pass)
        seen = ~np.isnan(p)
        l = l.copy()
        l[seen] = update_log_odds(l[seen], p[seen], prior)
        rows.append(l)
    return np.array(rows)


@app.function
def passes_to_turn_free(l_start, pass_step):
    """Fewest passes that bring a cell from l_start to l < 0 (p < 0.5): floor(l_start / |s|) + 1.

    pass_step s = inv_sensor(pass) - l_0. Returns 0 if l_start < 0 already, and None if s >= 0 (never).
    """
    if l_start < 0.0:
        return 0
    if pass_step >= 0.0:
        return None
    return math.floor(l_start / -pass_step) + 1


@app.function
def door_setup():
    """The door cell of section 3 (ours): 60 readings and the default sensor model of section 2."""
    return {"readings": 60, "p_hit": 0.7, "p_pass": 0.35, "prior": 0.5}


@app.function
def door_steps(n_closed, n_readings, hit_step, pass_step):
    """Terms inv_sensor(z_t) - l_0 of the door cell: n_closed hits (door closed), then passes (door open)."""
    return np.array([hit_step] * n_closed + [pass_step] * (n_readings - n_closed), dtype=float)


@app.function
def run_filter(steps, l0, l_min=-math.inf, l_max=math.inf):
    """Log odds after each step: l_t = min(max(l_{t-1} + step_t, l_min), l_max). Shape (T + 1,).

    The default bounds give the plain filter. The clamp is the np.clip of isaac-sim/lime_lab/mapping.py lines 95 to 97.
    """
    out = [float(l0)]
    for s in steps:
        out.append(min(max(out[-1] + float(s), l_min), l_max))
    return np.array(out)


@app.function
def closed_form_log_odds(steps, l0):
    """The unrolled update l_T = l_0 + sum_t (inv_sensor(z_t) - l_0). `steps` holds the terms in brackets."""
    return float(l0) + float(np.sum(steps))


@app.function
def teach_back_case():
    """The numbers of the teach-back question (ours)."""
    return {"prior": 0.5, "hits": 3, "passes": 2, "p_hit": 0.7, "p_pass": 0.4}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What are the log odds of a probability p? What is p = 0.5 in log odds?",
         "l = log(p / (1 - p)). p = 0.5 gives l = 0. The values p and 1 - p give l and -l."),
        ("Write the log-odds update of one cell for one reading.",
         "l_t = l_{t-1} + inv_sensor(z_t) - l_0 with inv_sensor(z_t) = log(p(m|z_t) / (1 - p(m|z_t))). "
         "Cells outside the beam keep l_{t-1}."),
        ("Why does the update subtract l_0?",
         "The inverse sensor model p(m|z_t) already holds the prior. Without -l_0 the prior would count once per reading."),
        ("How do you get the probability back from the log odds l?",
         "p = 1 - 1/(1 + e^l) = e^l / (1 + e^l). It maps the whole real line onto (0, 1)."),
        ("Why does the order of the readings not change the map? What breaks this?",
         "The log odds are a sum of terms, and a sum ignores their order. A clamp after each update breaks the sum."),
        ("Which inverse-sensor value leaves a cell unchanged?",
         "p(m|z) equal to the prior p(m). Then inv_sensor(z) - l_0 = 0, so the reading adds nothing."),
    ]


@app.function
def test_log_odds_textbook_values_and_inverse():
    assert log_odds(0.5) == 0.0
    assert abs(log_odds(0.75) - math.log(3.0)) < 1e-12  # odds 3 to 1
    assert abs(log_odds(0.1) + math.log(9.0)) < 1e-12  # odds 1 to 9
    p = np.linspace(0.001, 0.999, 999)
    assert np.allclose(log_odds(1.0 - p), -log_odds(p), rtol=0.0, atol=1e-12)
    assert np.allclose(prob_from_log_odds(log_odds(p)), p, rtol=0.0, atol=1e-12)
    assert abs(prob_from_log_odds(math.log(3.0)) - 0.75) < 1e-12
    # A step dl on the log-odds scale multiplies the odds by e^dl.
    for q, dl in [(0.2, 1.0), (0.8, -0.7), (0.5, 2.5)]:
        ratio = odds(prob_from_log_odds(log_odds(q) + dl)) / odds(q)
        assert abs(ratio - math.exp(dl)) < 1e-9


@app.function
def test_slope_matches_a_finite_difference():
    h = 1e-5
    for l in np.linspace(-6.0, 6.0, 25):
        central = (prob_from_log_odds(l + h) - prob_from_log_odds(l - h)) / (2.0 * h)
        assert abs(central - slope_dp_dl(l)) < 1e-9
    grid = np.linspace(-8.0, 8.0, 16_001)
    slopes = slope_dp_dl(grid)
    assert abs(slopes.max() - 0.25) < 1e-12 and abs(grid[slopes.argmax()]) < 1e-9


@app.function
def test_update_equals_bayes_by_enumeration():
    # Forward model of one cell (ours): p(hit | occupied) = 0.8, p(hit | free) = 0.3. Reading 1 = hit, 0 = pass.
    likelihood = {1: (0.8, 0.3), 0: (0.2, 0.7)}  # reading -> (p(z | occupied), p(z | free))
    for prior in (0.5, 0.3, 0.85):
        inverse = {z: prior * a / (prior * a + (1.0 - prior) * b) for z, (a, b) in likelihood.items()}
        for readings in ([1], [1, 1, 0], [0, 0, 1, 0, 1, 1, 1]):
            l = log_odds(prior)
            for z in readings:
                l = update_log_odds(l, inverse[z], prior)
            occupied, free = prior, 1.0 - prior  # Bayes rule over both states of the cell
            for z in readings:
                occupied *= likelihood[z][0]
                free *= likelihood[z][1]
            assert abs(prob_from_log_odds(l) - occupied / (occupied + free)) < 1e-12


@app.function
def test_monte_carlo_frequency_matches_the_filter():
    # 400,000 simulated cells: occupied with the prior 0.3, then 3 readings each, independent given the state.
    # About 33,000 cells show (hit, hit, pass). The standard error of their occupied share is about 0.003.
    # A tolerance of 5 standard errors fails a correct filter with a probability below 1e-6.
    rng = np.random.default_rng(11)
    prior, hit_if_occupied, hit_if_free, n = 0.3, 0.8, 0.3, 400_000
    occupied = rng.random(n) < prior
    hits = rng.random((n, 3)) < np.where(occupied, hit_if_occupied, hit_if_free)[:, None]
    chosen = hits[:, 0] & hits[:, 1] & ~hits[:, 2]
    after_hit = prior * hit_if_occupied / (prior * hit_if_occupied + (1.0 - prior) * hit_if_free)
    after_pass = prior * (1.0 - hit_if_occupied) / (prior * (1.0 - hit_if_occupied) + (1.0 - prior) * (1.0 - hit_if_free))
    l = log_odds(prior)
    for p_inv in (after_hit, after_hit, after_pass):
        l = update_log_odds(l, p_inv, prior)
    p = float(prob_from_log_odds(l))
    standard_error = math.sqrt(p * (1.0 - p) / chosen.sum())
    assert abs(occupied[chosen].mean() - p) < 5.0 * standard_error


@app.function
def test_corridor_map_equals_the_count_formula():
    # Independent route: count the passes and hits of each cell with integer cell indices, then add the terms.
    world = corridor()
    cells, width, readings = world["cells"], world["width"], world["readings"]
    p_hit, p_pass, prior = 0.7, 0.35, 0.4
    final = map_corridor(cells, readings, width, p_hit, p_pass, prior)[-1]
    l0 = math.log(prior / (1.0 - prior))
    for i in range(len(cells)):
        passes = sum(1 for z in readings if int(z // width) > i)
        hits = sum(1 for z in readings if int(z // width) == i)
        expected = l0 + passes * (math.log(p_pass / (1.0 - p_pass)) - l0) + hits * (math.log(p_hit / (1.0 - p_hit)) - l0)
        assert abs(final[i] - expected) < 1e-9


@app.function
def test_every_order_gives_the_same_map():
    from itertools import permutations

    world = corridor()
    six = world["readings"][:6]
    reference = map_corridor(world["cells"], six, world["width"], 0.7, 0.35, 0.3)[-1]
    for order in permutations(range(6)):
        final = map_corridor(world["cells"], six[list(order)], world["width"], 0.7, 0.35, 0.3)[-1]
        assert np.abs(final - reference).max() < 1e-12


@app.function
def test_clamp_makes_the_order_matter():
    hit, miss = float(log_odds(0.7)), float(log_odds(0.35))
    steps = door_steps(20, 60, hit, miss)
    rng = np.random.default_rng(5)
    plain = [run_filter(rng.permutation(steps), 0.0)[-1] for _ in range(200)]
    assert max(plain) - min(plain) < 1e-11  # no clamp: a sum, the same in any order
    assert abs(closed_form_log_odds(steps, 0.0) - plain[0]) < 1e-11
    forward = run_filter(steps, 0.0, -3.0, 4.0)
    backward = run_filter(steps[::-1], 0.0, -3.0, 4.0)
    assert forward.min() >= -3.0 and forward.max() <= 4.0
    assert forward[-1] == -3.0 and backward[-1] == 4.0  # with the clamp, the last readings win


@app.function
def test_passes_to_turn_free_matches_a_loop():
    for l_start in np.linspace(0.05, 20.05, 41):
        for step in (-0.2, float(log_odds(0.35)), float(log_odds(0.4)), -1.3, -3.0):
            l, k = float(l_start), 0
            while l >= 0.0:
                l += step
                k += 1
            assert passes_to_turn_free(float(l_start), step) == k
    assert passes_to_turn_free(-0.1, -0.5) == 0 and passes_to_turn_free(1.0, 0.2) is None


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Occupancy grid mapping in log odds

    A robot with known poses builds a map. It cuts the floor into cells and keeps one probability per cell.
    This probability is the chance that an obstacle fills the cell. Each range reading tells which cells the beam crossed and where it stopped.
    Log odds turn the Bayes update of one cell into one addition. This notebook lets you move every number of that addition.

    | Where this idea lives in the repository | File |
    |---|---|
    | Mapping lesson, Freiburg sheet 08 | [`mobile_robotics/sheet08_mapping/`](../../mobile_robotics/sheet08_mapping/README.md) |
    | Log odds and the 1D map in our solution | [`mobile_robotics/sheet08_mapping/solution.py`](../../mobile_robotics/sheet08_mapping/solution.py) |
    | A clamped log-odds grid of the TurtleBot lab | [`isaac-sim/lime_lab/mapping.py`](../../isaac-sim/lime_lab/mapping.py) |

    Notation: $m$ means "an obstacle fills the cell". The inverse sensor model $p(m \mid z_t)$ gives the belief from the prior and the one reading $z_t$.
    $l$ is the log odds of a cell, and $l_0$ is the log odds of the prior $p(m)$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Log odds: a scale with no ends

    A probability $p$ lies between 0 and 1. The odds $p/(1-p)$ compare "filled" with "free" and lie between 0 and infinity.
    Their logarithm, the log odds, can take any real value: $l = \log \frac{p}{1-p}$.
    The inverse is $p = 1 - \frac{1}{1 + e^{l}}$, and $p = 0.5$ gives $l = 0$ (Probabilistic Robotics, Section 4.2; Freiburg deck `12-occupancy-mapping` p29).
    On the log-odds scale one reading moves the belief by a fixed step $\Delta l$. On the probability scale the same step moves $p$ less as $p$ nears 0 or 1.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    scale = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"l &= \log \frac{\note{pnote}{\tangle{p}}}{1 - \tangle{p}} \\"
                r"l' &= l + \note{dnote}{\tangle{dl}}, \qquad p' = 1 - \frac{1}{1 + e^{\,l'}}"
                r"\end{aligned}"
            ),
            parameters={
                "p": {"value": 0.8, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": STATE},
                "dl": {"value": 1.0, "min_value": -3, "max_value": 3, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "pnote": "belief: chance that an obstacle fills the cell",
                "dnote": "step of one reading in log odds",
            },
            theme="light",
        )
    )
    return (scale,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, scale):
    _v, _v0 = scale.values, scale.committed_values
    belief_l = float(log_odds(_v["p"]))
    belief_next = float(prob_from_log_odds(belief_l + _v["dl"]))
    _l_before = float(log_odds(_v0["p"]))
    _grid = np.linspace(-8.0, 8.0, 321)
    _curve = [{"l": float(_a), "p": float(_b)} for _a, _b in zip(_grid, prob_from_log_odds(_grid))]
    _points = [
        {"l": belief_l, "p": float(_v["p"]), "name": "p"},
        {"l": belief_l + _v["dl"], "p": belief_next, "name": "p′"},
    ]
    scale_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-8, 8], grid: true, label: "log odds l" },
            y: { domain: [0, 1], grid: true, label: "probability p" },
            marks: [
                Plot.line(curve, { x: "l", y: "p", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.arrow(before, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX(rise, { x: "x", y1: "y1", y2: "y2", stroke: "#246bce", strokeWidth: 2 }),
                Plot.arrow(step, { x1: "x1", y1: "y", x2: "x2", y2: "y", stroke: "#a23b78", strokeWidth: 2.5 }),
                Plot.dot(points, { x: "l", y: "p", fill: "#246bce", r: 5 }),
                Plot.text(points, { x: "l", y: "p", text: "name", dx: -12, dy: -12, fill: "#246bce", fontSize: 14 }),
            ],
        })
        """,
        variables={
            "curve": _curve,
            "points": _points,
            "step": [{"x1": belief_l, "x2": belief_l + _v["dl"], "y": float(_v["p"])}],
            "rise": [{"x": belief_l + _v["dl"], "y1": float(_v["p"]), "y2": belief_next}],
            "before": [{"x1": _l_before, "y1": float(_v0["p"]), "x2": _l_before + _v0["dl"],
                        "y2": float(prob_from_log_odds(_l_before + _v0["dl"]))}],
        },
        width=620,
        height=320,
    )
    mo.vstack(
        [
            scale,
            scale_plot,
            mo.md(
                rf"""
                $l = \log\frac{{{_v["p"]:.2f}}}{{1 - {_v["p"]:.2f}}} = {belief_l:.3f}$. Adding $\Delta l = {_v["dl"]:.2f}$ gives
                $l' = {belief_l + _v["dl"]:.3f}$ and $p' = {belief_next:.3f}$.
                Gray: the curve $p(l)$. Blue: the belief before and after the step. Magenta: the step $\Delta l$.
                The dashed gray arrow is the step before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return belief_l, belief_next


@app.cell(hide_code=True)
def _(belief_l, belief_next, mo, scale):
    _p, _dl = scale.values["p"], scale.values["dl"]
    _mid = float(prob_from_log_odds(_dl)) - 0.5
    mo.md(rf"""
    **Analogy.** A bookmaker quotes odds, such as three to one. Each new fact multiplies the odds.
    Log odds turn each multiplication into an addition, as decibels do for sound power.

    **Do.** Predict first, then drag to check:

    1. Drag $p$ to 0.50. What is $l$?
    2. Compare $p = 0.90$ with $p = 0.10$. How do their log odds relate?
    3. Keep $\Delta l$ and drag $p$ from 0.50 towards 0.99. Does the jump of $p$ grow or shrink?

    **Observe.** The odds are now ${float(odds(_p)):.2f}$ to 1. The step multiplies them by
    $e^{{\Delta l}} = {float(odds(belief_next) / odds(_p)):.2f}$ and moves $p$ by ${belief_next - _p:+.3f}$.
    From $p = 0.5$ the same step moves $p$ by ${_mid:+.3f}$.
    The slope $dp/dl = p\,(1-p)$ is ${float(slope_dp_dl(belief_l)):.3f}$ here. Its largest value is ${float(slope_dp_dl(0.0)):.3f}$, at $p = 0.5$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _world = corridor()
    mo.md(rf"""
    ## 2. One addition per reading

    The robot updates each cell on its own. A reading $z_t$ ends in one cell: a hit. The beam crosses the cells before it: a pass.
    Cells behind the end point get no update. The inverse sensor model gives $p_{{\text{{hit}}}} = p(m \mid \text{{hit}})$ and $p_{{\text{{pass}}}} = p(m \mid \text{{pass}})$.
    In log odds, Bayes rule becomes one addition per cell (Probabilistic Robotics, Table 9.1; deck `12-occupancy-mapping` p30 and p31):

    $$l_t = l_{{t-1}} + \text{{inv\_sensor}}(z_t) - l_0, \qquad \text{{inv\_sensor}}(z_t) = \log\frac{{p(m \mid z_t)}}{{1 - p(m \mid z_t)}}, \qquad l_0 = \log\frac{{p(m)}}{{1 - p(m)}}.$$

    The term $-l_0$ removes the prior, because $p(m \mid z_t)$ already holds it.
    The corridor below has {len(_world["cells"])} cells of {_world["width"]:.0f} cm. A wall stands at {_world["wall"]:.0f} cm.
    A person stands in the beam at {_world["person"]:.0f} cm for the first {_world["person_readings"]} readings, then leaves.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    sensor = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"l_t = l_{t-1} + \text{inv\_sensor}(z_t) - l_0, \quad t = 1, \dots, \note{nnote}{\tangle{n}} \\"
                r"p_{\text{hit}} = \note{hnote}{\tangle{phit}}, \quad p_{\text{pass}} = \note{anote}{\tangle{ppass}},"
                r" \quad p(m) = \note{rnote}{\tangle{prior}}"
                r"\end{gathered}"
            ),
            parameters={
                "n": {"value": 6, "min_value": 1, "max_value": 40, "step": 1, "digits": 0, "color": DATA},
                "phit": {"value": 0.7, "min_value": 0.51, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "ppass": {"value": 0.35, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
                "prior": {"value": 0.5, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={
                "nnote": "readings so far",
                "hnote": "after a hit: the beam ends here",
                "anote": "after a pass: the beam crosses",
                "rnote": "prior: before any reading",
            },
            theme="light",
        )
    )
    return (sensor,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sensor):
    _v, _v0 = sensor.values, sensor.committed_values
    world = corridor()
    _cells, _w, _z = world["cells"], world["width"], world["readings"]
    _n = int(_v["n"])
    history = map_corridor(_cells, _z[:_n], _w, _v["phit"], _v["ppass"], _v["prior"])
    _before = map_corridor(_cells, _z[: int(_v0["n"])], _w, _v0["phit"], _v0["ppass"], _v0["prior"])[-1]
    _outline = []
    for _c, _q in zip(_cells, prob_from_log_odds(_before)):
        _outline += [{"x": float(_c), "p": float(_q)}, {"x": float(_c + _w), "p": float(_q)}]
    # A cell counts as seen once a reading updates it: a pass or a hit.
    _seen = np.zeros(len(_cells), dtype=bool)
    for _r in _z[:_n]:
        _seen |= ~np.isnan(inverse_sensor_1d(_cells, _r, _w, _v["phit"], _v["ppass"]))
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 250], label: "cell position [cm]" },
            y: { domain: [0, 1.12], ticks: [0, 0.25, 0.5, 0.75, 1], grid: true, label: "p(occupied)" },
            marks: [
                Plot.rectY(bars.filter(d => d.seen), { x1: "x1", x2: "x2", y: "p", fill: "#246bce", fillOpacity: 0.85, insetLeft: 1, insetRight: 1 }),
                Plot.rectY(bars.filter(d => !d.seen), { x1: "x1", x2: "x2", y: "p", fill: "#246bce", fillOpacity: 0.2, insetLeft: 1, insetRight: 1 }),
                Plot.line(before, { x: "x", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([prior], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.ruleX([person], { y1: 0, y2: 1, stroke: "#aaaaaa", strokeWidth: 2 }),
                Plot.ruleX([wall], { y1: 0, y2: 1, stroke: "#444444", strokeWidth: 2 }),
                Plot.text([{ x: person, t: "person" }, { x: wall, t: "wall" }],
                    { x: "x", y: 0.52, text: "t", dx: 5, textAnchor: "start", fill: "#444444", stroke: "white", strokeWidth: 3, fontSize: 12 }),
                Plot.ruleX(ticks, { x: "z", y1: 1.04, y2: 1.12, stroke: "#147a68", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={
            "bars": [{"x1": float(_c), "x2": float(_c + _w), "p": float(_q), "seen": bool(_s)}
                     for _c, _q, _s in zip(_cells, prob_from_log_odds(history[-1]), _seen)],
            "before": _outline,
            "ticks": [{"z": float(_r)} for _r in _z[:_n]],
            "prior": float(_v["prior"]),
            "wall": world["wall"],
            "person": world["person"],
        },
        width=520,
        height=300,
    )
    _names = {k: f"{k} cell, {x:.0f} cm" for k, x in world["watch"].items()}
    _rows = [
        {"t": t, "l": float(history[t, int(world["watch"][k] // _w)]), "cell": _names[k]}
        for k in ("wall", "person", "free")
        for t in range(_n + 1)
    ]
    history_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, n], label: "reading t", ticks: Math.min(n, 8), tickFormat: "d" },
            y: { grid: true, label: "log odds l" },
            color: { legend: true, domain: names, range: ["#173f7a", "#246bce", "#75a7ff"] },
            marks: [
                Plot.ruleY([l0], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "l", stroke: "cell", strokeWidth: 2 }),
                Plot.dot(rows, { x: "t", y: "l", fill: "cell", r: 2.5 }),
            ],
        })
        """,
        variables={
            "rows": _rows,
            "n": _n,
            "names": [_names["wall"], _names["person"], _names["free"]],
            "l0": float(log_odds(_v["prior"])),
        },
        width=420,
        height=300,
    )
    mo.vstack(
        [
            sensor,
            mo.hstack([map_plot, history_plot], justify="start", gap=1, wrap=True),
            mo.md(
                rf"""
                Left: the belief $p$ of each cell after $n = {_n}$ readings (blue bars). Pale bars: cells that no reading has reached yet.
                Teal ticks at the top: the readings. Gray lines: the wall and the person. Purple: the prior.
                The dashed gray outline is the map before your last drag. Right: the log odds of three cells. Each dot is one addition.
                """
            ),
        ],
        gap=0.6,
    )
    return history, world


@app.cell(hide_code=True)
def _(history, mo, sensor, world):
    _v = sensor.values
    _l0 = float(log_odds(_v["prior"]))
    _hit, _pass = float(log_odds(_v["phit"])) - _l0, float(log_odds(_v["ppass"])) - _l0
    _col = {k: int(x // world["width"]) for k, x in world["watch"].items()}
    _l_person = _l0 + world["person_readings"] * _hit
    _k = passes_to_turn_free(_l_person, _pass)
    _person_text = (f"turns free after reading {world['person_readings'] + _k}" if _k is not None
                    else "never turns free, because a pass does not lower it")
    _free_l = float(history[-1, _col["free"]])
    mo.md(rf"""
    **Analogy.** Each cell keeps a tally. A hit adds points, and a pass takes points away.
    A cell behind the wall gets no entry, so its tally stays at the start value.

    **Do.** Predict first, then drag to check:

    1. Drag $n$ down to 3. Which cells has the robot seen, and which still hold the prior?
    2. The person leaves after reading 3. After which reading does the person's cell turn free ($p < 0.5$)?
    3. Set $p_{{\text{{pass}}}}$ equal to the prior $p(m)$. Do the passed cells still move?

    **Observe.** Each pass adds $\text{{inv\_sensor}} - l_0 = {_pass:+.3f}$, and each hit adds ${_hit:+.3f}$.
    After {int(_v["n"])} readings the free cell at {world["watch"]["free"]:.0f} cm holds $l = {_free_l:.2f}$, so $p = {float(prob_from_log_odds(_free_l)):.3f}$.
    The wall cell holds $p = {float(prob_from_log_odds(history[-1, _col["wall"]])):.3f}$. The person's cell {_person_text}.
    The cell at {world["watch"]["behind"]:.0f} cm gets no reading. It keeps the prior, $p = {float(prob_from_log_odds(history[-1, _col["behind"]])):.2f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _door = door_setup()
    mo.md(rf"""
    ## 3. The order of the readings, and the clamp

    Unroll the update from $l_0$: $l_T = l_0 + \sum_{{t=1}}^{{T}}\big(\text{{inv\_sensor}}(z_t) - l_0\big)$.
    A sum does not depend on the order of its terms. So every order of the readings gives the same map (sheet 08, Ex 3).
    Map libraries such as OctoMap clamp $l$ to a band $[l_{{\min}}, l_{{\max}}]$ after each update (Hornung et al., Autonomous Robots 2013).
    The TurtleBot lab does the same in `isaac-sim/lime_lab/mapping.py` lines 95 to 97.
    The clamp lets the map forget old readings, for example when a door opens. A clamped map is no longer a sum, so the order matters.

    The door cell below uses the default sensor model of section 2: $p_{{\text{{hit}}}} = {_door["p_hit"]:.2f}$,
    $p_{{\text{{pass}}}} = {_door["p_pass"]:.2f}$ and $p(m) = {_door["prior"]:.2f}$. It gets {_door["readings"]} readings.
    The door stays closed for the first readings, then opens.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    clamp = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"l_T = l_0 + \sum_{t=1}^{T} \big(\text{inv\_sensor}(z_t) - l_0\big) \\"
                r"\text{door closed for } t \le \note{cnote}{\tangle{nclosed}}, \qquad"
                r" l_t \in [\note{lonote}{\tangle{lmin}},\ \note{hinote}{\tangle{lmax}}]"
                r"\end{gathered}"
            ),
            parameters={
                "nclosed": {"value": 20, "min_value": 1, "max_value": 50, "step": 1, "digits": 0, "color": DATA},
                "lmin": {"value": -3.0, "min_value": -10, "max_value": -0.5, "step": 0.1, "digits": 1, "color": MODEL},
                "lmax": {"value": 4.0, "min_value": 0.5, "max_value": 10, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={
                "cnote": "hits while the door is closed",
                "lonote": "clamp floor",
                "hinote": "clamp ceiling",
            },
            theme="light",
        )
    )
    return (clamp,)


@app.cell(hide_code=True)
def _(ObservablePlot, clamp, mo):
    _v = clamp.values
    _door = door_setup()
    _total, _nc = _door["readings"], int(_v["nclosed"])
    door_l0 = float(log_odds(_door["prior"]))
    door_hit = float(log_odds(_door["p_hit"])) - door_l0
    door_pass = float(log_odds(_door["p_pass"])) - door_l0
    door_forward = door_steps(_nc, _total, door_hit, door_pass)
    _runs = {
        "real": (run_filter(door_forward, door_l0), run_filter(door_forward, door_l0, _v["lmin"], _v["lmax"])),
        "reverse": (run_filter(door_forward[::-1], door_l0), run_filter(door_forward[::-1], door_l0, _v["lmin"], _v["lmax"])),
    }
    _low = min(float(min(a.min(), b.min())) for a, b in _runs.values())
    _high = max(float(max(a.max(), b.max())) for a, b in _runs.values())
    _domain = [min(_low, _v["lmin"]) - 1.0, max(_high, _v["lmax"]) + 1.0]
    _code = """
        Plot.plot({
            width, height, title,
            x: { domain: [0, T], label: "reading t" },
            y: { domain: ydomain, grid: true, label: "log odds l" },
            color: { legend: true, domain: ["no clamp", "clamp"], range: ["#246bce", "#444444"] },
            marks: [
                Plot.areaY(band, { x: "t", y1: "lo", y2: "hi", fill: "#6f5cbd", fillOpacity: 0.14 }),
                Plot.ruleY([lo, hi], { stroke: "#6f5cbd", strokeWidth: 1 }),
                Plot.ruleY([0], { stroke: "#222222", strokeWidth: 1 }),
                Plot.ruleX([change], { stroke: "#888888", strokeWidth: 1.5 }),
                Plot.text([{ t: change, label: changeLabel }],
                    { x: "t", frameAnchor: "top", dy: 6, dx: 4, textAnchor: "start", text: "label", fill: "#444444", fontSize: 12 }),
                Plot.line(rows, { x: "t", y: "l", stroke: "map", strokeWidth: 2 }),
            ],
        })
    """

    def _panel(name, title, change, change_label):
        _plain, _clamped = _runs[name]
        _rows = [{"t": t, "l": float(x), "map": "no clamp"} for t, x in enumerate(_plain)]
        _rows += [{"t": t, "l": float(x), "map": "clamp"} for t, x in enumerate(_clamped)]
        return ObservablePlot(
            _code,
            variables={
                "rows": _rows,
                "band": [{"t": 0, "lo": _v["lmin"], "hi": _v["lmax"]}, {"t": _total, "lo": _v["lmin"], "hi": _v["lmax"]}],
                "lo": _v["lmin"],
                "hi": _v["lmax"],
                "T": _total,
                "ydomain": _domain,
                "change": change,
                "changeLabel": change_label,
                "title": title,
            },
            width=470,
            height=300,
        )

    door_runs = _runs
    mo.vstack(
        [
            clamp,
            mo.hstack(
                [
                    _panel("real", "Real order: closed, then open", _nc, "door opens"),
                    _panel("reverse", "Reverse order: open, then closed", _total - _nc, "door closes"),
                ],
                justify="start",
                gap=1,
                wrap=True,
            ),
            mo.md(
                rf"""
                Left: the real order, with the door closed for the first {_nc} readings. Right: the same readings in reverse order.
                Blue: no clamp. Dark gray: with the clamp. Purple band: $[l_{{\min}}, l_{{\max}}]$. The thin gray line marks the change of the door.
                """
            ),
        ],
        gap=0.6,
    )
    return door_forward, door_hit, door_l0, door_pass, door_runs


@app.cell(hide_code=True)
def _(clamp, door_forward, door_hit, door_l0, door_pass, door_runs, mo):
    _v = clamp.values
    _nc = int(_v["nclosed"])
    _plain_open = door_l0 + _nc * door_hit
    _clamped_open = float(door_runs["real"][1][_nc])
    _k_plain = passes_to_turn_free(_plain_open, door_pass)
    _k_clamp = passes_to_turn_free(_clamped_open, door_pass)
    mo.md(rf"""
    **Analogy.** A tally counter with a stop at each end. Without stops, the same votes give the same total in any order.
    With stops, votes past a stop get lost, so the last votes win.

    **Do.** Predict first, then drag to check:

    1. Do the two blue lines end at the same value? Read the end values in both plots.
    2. Drag the closed time from 20 to 40. How does the number of passes that clear the cell change, with and without the clamp?
    3. Raise $l_{{\max}}$ to 8. Does the clamped map follow the open door faster or slower?

    **Observe.** Without the clamp both orders end at $l = {closed_form_log_odds(door_forward, door_l0):.2f}$.
    With the clamp the real order ends at ${float(door_runs["real"][1][-1]):.2f}$ and the reverse order at ${float(door_runs["reverse"][1][-1]):.2f}$.
    After the door opens, the clamped cell turns free after {_k_clamp} passes. The plain cell needs {_k_plain} passes.
    The clamp also keeps $p$ between ${float(prob_from_log_odds(_v["lmin"])):.3f}$ and ${float(prob_from_log_odds(_v["lmax"])):.3f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: Bayes rule becomes one addition": mo.md(r"""
            Take one cell. Assume that the readings are independent, given the state of the cell. Bayes rule then gives

            $$p(m \mid z_{1:t}) = \frac{p(z_t \mid m)\, p(m \mid z_{1:t-1})}{p(z_t \mid z_{1:t-1})}.$$

            Bayes rule turns the forward model into the inverse model: $p(z_t \mid m) = p(m \mid z_t)\, p(z_t) / p(m)$. Insert it:

            $$p(m \mid z_{1:t}) = \frac{p(m \mid z_t)\, p(z_t)\, p(m \mid z_{1:t-1})}{p(m)\, p(z_t \mid z_{1:t-1})}.$$

            Write the same line for $\neg m$ and divide. The unknown terms $p(z_t)$ and $p(z_t \mid z_{1:t-1})$ cancel:

            $$\frac{p(m \mid z_{1:t})}{p(\neg m \mid z_{1:t})} = \frac{p(m \mid z_t)}{p(\neg m \mid z_t)} \cdot \frac{p(m \mid z_{1:t-1})}{p(\neg m \mid z_{1:t-1})} \cdot \frac{p(\neg m)}{p(m)}.$$

            Take the logarithm: $l_t = \text{inv\_sensor}(z_t) + l_{t-1} - l_0$ (Probabilistic Robotics, Section 4.2; deck `12-occupancy-mapping` p18 to p30).
            `test_update_equals_bayes_by_enumeration` compares the filter with Bayes rule over both states of the cell.
            `test_monte_carlo_frequency_matches_the_filter` compares it with 400,000 simulated cells.
            """),
            "Derivation: back to the probability, and the slope": mo.md(rf"""
            Take the exponential of $l = \log(p/(1-p))$ and solve for $p$:

            $$e^{{l}} = \frac{{p}}{{1-p}} \quad\Longrightarrow\quad p = \frac{{e^{{l}}}}{{1 + e^{{l}}}} = 1 - \frac{{1}}{{1 + e^{{l}}}}.$$

            Differentiate the middle form with the quotient rule:

            $$\frac{{dp}}{{dl}} = \frac{{e^{{l}}\,(1 + e^{{l}}) - e^{{l}}\,e^{{l}}}}{{(1 + e^{{l}})^2}} = \frac{{e^{{l}}}}{{(1 + e^{{l}})^2}} = p\,(1-p).$$

            The slope peaks at $p = 0.5$ with the value ${float(slope_dp_dl(0.0)):.2f}$. So one unit of log odds moves $p$ by a quarter at most.
            `test_log_odds_textbook_values_and_inverse` and `test_slope_matches_a_finite_difference` check these lines.
            """),
            "Derivation: the order, and the passes that clear a cell": mo.md(r"""
            Unroll the recursion from $l_0$: $l_T = l_0 + \sum_{t=1}^{T}\big(\text{inv\_sensor}(z_t) - l_0\big)$.
            A swap of two readings swaps two terms of the sum. Any order is a chain of swaps, so every order gives the same $l_T$.
            The proof needs two conditions. Each term depends only on its own reading. Nothing changes $l$ between two updates.
            A clamp breaks the second condition.

            A pass adds the step $s < 0$. A cell at $l \ge 0$ turns free ($l < 0$) after $\lfloor l / |s| \rfloor + 1$ passes.
            `test_every_order_gives_the_same_map`, `test_clamp_makes_the_order_matter` and `test_passes_to_turn_free_matches_a_loop` check these claims.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _case = teach_back_case()
    _prior, _hits, _passes = _case["prior"], _case["hits"], _case["passes"]
    _p_hit, _p_pass = _case["p_hit"], _case["p_pass"]
    _l0 = float(log_odds(_prior))
    _hit, _pass = float(log_odds(_p_hit)) - _l0, float(log_odds(_p_pass)) - _l0
    _l = closed_form_log_odds([_hit] * _hits + [_pass] * _passes, _l0)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A cell starts at the prior $p(m) = {_prior:.1f}$. It sees {_hits} hits with $p_{{\text{{hit}}}} = {_p_hit:.1f}$
            and {_passes} passes with $p_{{\text{{pass}}}} = {_p_pass:.1f}$. What is its probability now?
            Does the order of the readings matter? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    $l = l_0 + {_hits} \cdot ({_hit:+.3f}) + {_passes} \cdot ({_pass:+.3f}) = {_l0:.3f} {_hits * _hit:+.3f} {_passes * _pass:+.3f} = {_l:.3f}$.
                    So $p = 1 - 1/(1 + e^{{{_l:.3f}}}) = {float(prob_from_log_odds(_l)):.3f}$.
                    The order does not matter: the log odds are a sum, and no clamp acts.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the first derivation.
            Then read Probabilistic Robotics by Thrun, Burgard and Fox, Sections 4.2 and 9.2.
            The Freiburg deck `12-occupancy-mapping` covers the same steps on p27 to p31 (private copy).
            Sheet 08, Ex 2 and Ex 3, runs this filter on the readings of the sheet.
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
