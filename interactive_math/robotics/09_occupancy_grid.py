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
    """Log odds l = log(p / (1 - p)) of a probability p in (0, 1). log is the natural logarithm. p can be an array.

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
    """Odds p / (1 - p) in favour of 'occupied': how much more likely 'occupied' is than 'free'."""
    p = np.asarray(p, dtype=float)
    return p / (1.0 - p)


@app.function
def slope_dp_dl(l):
    """dp/dl = p (1 - p) at the log odds l: the change of p per unit of log odds."""
    p = prob_from_log_odds(l)
    return p * (1.0 - p)


@app.function
def largest_move(dl):
    """Where one step dl of log odds moves p most: (p_star, jump) with p_star = p(-dl/2) and jump = 2 p(dl/2) - 1.

    p(l) is prob_from_log_odds. The move f(l) = p(l + dl) - p(l) has f'(l) = p'(l + dl) - p'(l).
    The slope p' is even and falls with |l|, so f' = 0 where l + dl = -l, that is at l = -dl/2.
    There f = p(dl/2) - p(-dl/2) = 2 p(dl/2) - 1, because p(-l) = 1 - p(l). This equals tanh(dl/4). Ours.
    """
    return float(prob_from_log_odds(-0.5 * dl)), 2.0 * float(prob_from_log_odds(0.5 * dl)) - 1.0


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

    The robot stands at 0 cm, and its beam points along the corridor (+x).
    A person stands in the beam at 73 to 76 cm for the first 3 readings, then leaves.
    Every later reading is 155 cm plus Gaussian noise with a standard deviation of 3 cm. Seeded.
    """
    rng = np.random.default_rng(1)
    readings = 155.0 + 3.0 * rng.standard_normal(40)
    readings[:3] = (74.0, 76.0, 73.0)
    return {
        "cells": np.arange(0.0, 250.0, 10.0),
        "width": 10.0,
        "robot": 0.0,
        "wall": 155.0,
        "person": 74.0,
        "person_readings": 3,
        "readings": readings,
        "watch": {"free": 30.0, "person": 70.0, "wall": 150.0, "behind": 200.0},
    }


@app.function
def inverse_sensor_1d(cells, z, width, p_hit, p_pass):
    """p(m_i | z) for the 1D cells [c_i, c_i + width) and one reading z. NaN means: no update.

    The beam starts at the robot at 0 cm. pass: the beam crosses the whole cell (c_i + width <= z), so p_pass.
    hit: the cell holds the end point z, so p_hit. Cells behind the end point get no update.
    Shape of the laser model of deck 12 p44; a 1D version of scan_cells in mobile_robotics/sheet08_mapping/solution.py.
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
def readings_reaching(readings, x):
    """The readings t = 1, 2, ... whose end point z_t lies at x [cm] or further. Their beams reach the cell that starts at x."""
    return [t + 1 for t, z in enumerate(readings) if z >= x]


@app.function
def first_free_reading(l_series, start=1, tol=1e-9):
    """First reading t >= start after which a cell is free: p < 0.5, so l_t < 0. None if no such reading.

    l_series[t] holds the log odds after reading t, and l_series[0] holds l_0.
    A cell at l = 0 exactly has p = 0.5, which is not free. Floats can turn that exact 0 into -2e-16.
    So a cell counts as free only when l_t < -tol.
    """
    l = np.asarray(l_series, dtype=float)
    free = np.flatnonzero(l[start:] < -tol)
    return int(free[0]) + start if free.size else None


@app.function
def passes_to_turn_free(l_start, pass_step, tol=1e-9):
    """Fewest passes that bring a cell from l_start to l < 0 (p < 0.5): floor((l_start + tol) / |s|) + 1.

    pass_step s = inv_sensor(pass) - l_0. Returns 0 if the cell is free already, and None if s >= 0 (never).
    The tolerance tol is the one of first_free_reading. At l_start = j |s| exactly, j passes give l = 0 (not free).
    """
    if l_start < -tol:
        return 0
    if pass_step >= 0.0:
        return None
    return math.floor((l_start + tol) / -pass_step) + 1


@app.function
def person_cell_reading(history, col, pass_step, n_total):
    """What section 2 says about the person's cell, from the plotted history: (kind, t).

    history holds the rows l_0 ... l_n of map_corridor, and col is the column of the person's cell.
    ('free', t): the cell is free after reading t, the first such reading of the history.
    ('never', None): the cell is not free, and a pass does not lower it (pass_step >= 0).
    ('not yet', None): the cell is not free, and the history stops before reading n_total.
    ('after the run', t): the cell is not free after all n_total readings. More passes would free it after reading t.
    The sliders keep p_pass <= 0.5 < p_hit. So a hit can lower the cell only when a pass lowers it too.
    """
    t = first_free_reading(history[:, col])
    if t is not None:
        return "free", t
    if pass_step >= 0.0:
        return "never", None
    n = len(history) - 1
    if n < n_total:
        return "not yet", None
    return "after the run", n + passes_to_turn_free(float(history[-1, col]), pass_step)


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

    The default bounds give the plain filter. The clamp is the np.clip in OccupancyGrid2D.integrate_scan (isaac-sim/lime_lab/mapping.py).
    """
    out = [float(l0)]
    for s in steps:
        out.append(min(max(out[-1] + float(s), l_min), l_max))
    return np.array(out)


@app.function
def closed_form_log_odds(steps, l0):
    """The unrolled update without a clamp: l_T = l_0 + sum_t (inv_sensor(z_t) - l_0). `steps` holds the terms in brackets."""
    return float(l0) + float(np.sum(steps))


@app.function
def passes_after_opening(run, n_closed, pass_step):
    """What section 3 says about the door cell: (k, shown). After the door opens, k passes turn the cell free.

    shown is True when the plotted run holds that reading. Then k comes from first_free_reading on the run.
    Otherwise k comes from passes_to_turn_free: the passes that a longer run would need.
    """
    t = first_free_reading(run, start=n_closed + 1)
    if t is not None:
        return t - n_closed, True
    return passes_to_turn_free(float(run[n_closed]), pass_step), False


@app.function
def prob_text(p):
    """p as text: three decimals, more near 0 or 1. The distance to 0 or 1 keeps two digits, so the text never shows 0 or 1."""
    gap = max(min(float(p), 1.0 - float(p)), 1e-15)
    return f"{float(p):.{max(3, math.floor(-math.log10(gap)) + 2)}f}"


@app.function
def teach_back_case():
    """The numbers of the teach-back question (ours). p_pass = 1 - p_hit, so a pass cancels a hit."""
    return {"prior": 0.5, "hits": 3, "passes": 2, "p_hit": 0.7, "p_pass": 0.3}


@app.function
def vote_log_odds(says_yes, q):
    """Log odds of a yes-or-no fact after camera views say yes (True) or no (False). Prior 0.5, so l_0 = 0.

    Each view is right with probability q, independent of the others. With the prior 0.5 the inverse sensor model is
    p(m | yes) = q and p(m | no) = 1 - q, so each yes adds log(q / (1 - q)) and each no subtracts it (update_log_odds).
    """
    l = 0.0
    for yes in says_yes:
        l = float(update_log_odds(l, q if yes else 1.0 - q, 0.5))
    return l


@app.function
def majority_accuracy(n, q):
    """Probability that a plain majority of n independent views is right, when each view is right with probability q.

    Binomial sum over k > n / 2 right views. A tie (even n) leaves l = 0, p = 0.5: it counts as a coin flip.
    """
    right = sum(math.comb(n, k) * q ** k * (1.0 - q) ** (n - k) for k in range(n // 2 + 1, n + 1))
    if n % 2 == 0:
        right += 0.5 * math.comb(n, n // 2) * (q * (1.0 - q)) ** (n // 2)
    return right


@app.function
def label_log_likelihoods(votes, n_labels, q):
    """log p(votes | true label c) for each label c. A view names the true label with probability q.

    Its errors spread evenly over the other n_labels - 1 labels. votes holds one label index per view.
    """
    counts = np.bincount(np.asarray(votes, dtype=int), minlength=n_labels)
    return counts * math.log(q) + (len(votes) - counts) * math.log((1.0 - q) / (n_labels - 1))


@app.function
def vote_setup():
    """The views of the label derivation (ours): each view is right with probability q."""
    return {"q": 0.7, "views": (1, 3, 9, 25)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What are the log odds of a probability p? What is p = 0.5 in log odds?",
         "l = log(p / (1 - p)) with the natural logarithm. p = 0.5 gives l = 0. The values p and 1 - p give l and -l."),
        ("Write the log-odds update of one cell for one reading.",
         "$l_{t}$ = $l_{t-1}$ + inv_sensor($z_{t}$) - $l_{0}$ with inv_sensor($z_{t}$) = log(p(m|$z_{t}$) / (1 - p(m|$z_{t}$))). "
         "Cells outside the beam keep $l_{t-1}$."),
        ("Why does the update subtract $l_{0}$?",
         "The inverse sensor model p(m|$z_{t}$) already holds the prior. Without -$l_{0}$ the prior would count once per reading."),
        ("How do you get the probability back from the log odds l?",
         "p = 1 - 1/(1 + $e^{l}$) = $e^{l}$ / (1 + $e^{l}$). It maps the whole real line onto (0, 1)."),
        ("Why does the order of the readings not change the map? What breaks this?",
         "The log odds are a sum of terms, and a sum ignores their order. A clamp after each update breaks the sum."),
        ("When does a reading raise a cell, lower it, or leave it unchanged?",
         "The reading adds inv_sensor(z) - $l_{0}$. This term is positive if p(m|z) > p(m) and negative if p(m|z) < p(m). "
         "Equal values add nothing."),
        ("Many camera views say yes or no to 'this object is a chair'. When is a majority vote the Bayes decision?",
         "When the views are independent, each is right with the same probability q > 0.5, and the prior is 0.5. "
         "Each view adds +- log(q / (1 - q)), so the sign of the log odds is the majority."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Odds: p over 1 minus p",
         r"The odds of an event with probability $p$ are $p/(1-p)$."),
        ("T2", "Bayes rule for one cell",
         r"Bayes rule: $p(m \mid z) = p(z \mid m)\, p(m) / p(z)$, the likelihood times the prior over the evidence."),
        ("T3", "Log turns products into sums",
         "The logarithm of a product of positive numbers is the sum of their logarithms."),
        ("T4", "A sum ignores the order",
         "A sum of numbers has the same value in every order of its terms."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Log odds: a scale without ends", ["T1", "T3"]),
        ("A", "One addition per reading", ["L", "T2"]),
        ("O", "Order free until a clamp acts", ["A", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Prior 0.5. A hit comes with probability 0.8 from a filled cell and 0.3 from a free one. "
         "What is p(filled) after one hit?",
         "0.73", ["0.8", "0.5", "0.55"],
         r"Bayes rule: $0.8 \cdot 0.5 / (0.8 \cdot 0.5 + 0.3 \cdot 0.5) = 0.4/0.55 = 0.73$. "
         "The option 0.8 takes the likelihood of a hit for the posterior. 0.55 is the evidence, not the posterior. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        ("footing", "The prior odds are 1 to 4. A reading has the likelihood ratio 8. What are the posterior odds?",
         "2 to 1", ["8.25 to 1", "1 to 32"],
         r"Posterior odds are the likelihood ratio times the prior odds: $8 \cdot 1/4 = 2$. "
         "The option 8.25 adds the ratio to the odds; 1 to 32 divides by it. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 2."),
        ("footing", "What is log 2 + log 8?",
         "log 16", ["log 10", "log 4"],
         r"The logarithm turns a product into a sum: $\log 2 + \log 8 = \log(2 \cdot 8)$. "
         "The option log 10 adds the numbers inside the logarithm. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 2."),
        (1, "What are the log odds of p = 0.5?",
         "0", ["0.5", "1", "-0.69"],
         r"The odds of 0.5 are $0.5/0.5 = 1$ (T1), and $\log 1 = 0$. "
         r"The option $-0.69$ is $\log 0.5$: the log of the probability, not of the odds."),
        (1, "One reading adds the log-odds step 1 to a cell at p = 0.5 and to a cell at p = 0.99. Which p moves more?",
         "The cell at p = 0.5", ["The cell at p = 0.99", "Both by the same amount"],
         r"The slope $dp/dl = p\,(1-p)$ is largest at $p = 0.5$ (second derivation). "
         "Near 1 the same step barely moves p. Equal moves would hold on the log-odds scale, not on the p scale."),
        (2, "The prior is p(m) = 0.3, and $p_{\\mathrm{hit}}$ = 0.3. What does a hit do to a cell?",
         "It changes nothing", ["It raises the cell", "It lowers the cell"],
         r"A hit adds $\text{inv\_sensor} - l_0 = \log(0.3/0.7) - \log(0.3/0.7) = 0$. "
         r"The inverse model already holds the prior. A hit raises a cell only if $p_{\text{hit}} > p(m)$."),
        (2, "$p_{\\mathrm{hit}}$ = 0.7, $p_{\\mathrm{pass}}$ = 0.35 and p(m) = 0.5. How many passes undo one hit?",
         "About 1.4", ["Exactly 1", "About 0.7"],
         r"A hit adds $\log(0.7/0.3) = 0.85$ and a pass adds $\log(0.35/0.65) = -0.62$. "
         "So one hit weighs as much as 1.37 passes. Exactly 1 would need $p_{\\mathrm{pass}}$ = 1 - $p_{\\mathrm{hit}}$."),
        (3, "No clamp. You shuffle the 60 readings of the door cell. What happens to its final log odds?",
         "They stay the same", ["The last readings decide them", "They move towards 0"],
         r"Without a clamp, $l_T = l_0 + \sum_t (\text{inv\_sensor}(z_t) - l_0)$, and a sum ignores the order (T4). "
         "The last readings win only with a clamp."),
        (3, "The door stays closed for 40 readings, then opens. Compared with no clamp, when does $l_{\\mathrm{max}}$ = 4 free the cell?",
         "After fewer passes", ["After more passes", "After the same number of passes"],
         r"The clamp stops the hits at $l_{\max} = 4$. Then 7 passes clear the cell. "
         "Without the clamp, 40 hits pile up 33.9, and 55 passes would be needed: more than the run holds."),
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
def test_log_odds_textbook_values_and_inverse():
    assert log_odds(0.5) == 0.0
    assert abs(log_odds(0.75) - math.log(3.0)) < 1e-12  # odds 3 to 1 in favour
    assert abs(log_odds(0.1) + math.log(9.0)) < 1e-12  # odds 1 to 9 in favour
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
def test_largest_move_of_a_step_matches_a_grid_search():
    # A grid of l with a spacing of 1e-4. The move is flat at its maximum, so the grid misses that value by below 1e-9.
    grid = np.linspace(-12.0, 12.0, 240_001)
    for dl in (0.3, 1.0, -1.0, 3.0, -3.0):
        move = prob_from_log_odds(grid + dl) - prob_from_log_odds(grid)
        i = int(np.argmax(np.abs(move)))
        p_star, jump = largest_move(dl)
        assert abs(float(prob_from_log_odds(grid[i])) - p_star) < 1e-4
        assert abs(float(move[i]) - jump) < 1e-8 and abs(jump - math.tanh(dl / 4.0)) < 1e-12
    # Do task 3 of section 1: from p = 0.5 towards 0.99 a positive step moves p less and less.
    # A negative step first moves p more, up to p_star = p(-dl/2) > 0.5.
    p = np.linspace(0.5, 0.99, 50)
    for dl in (0.05, 1.0, 3.0, -1.0, -3.0):
        move = np.abs(prob_from_log_odds(log_odds(p) + dl) - p)
        assert bool(np.all(np.diff(move) < 0.0)) == (dl > 0.0)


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
def test_person_cell_reading_matches_exact_odds():
    # Independent route: exact odds with fractions. Each update multiplies the odds by odds(p(m|z)) / odds(p(m)).
    from fractions import Fraction

    def exact_odds(q):
        return Fraction(round(100 * q), 100 - round(100 * q))  # the sliders hold 2 decimals

    world = corridor()
    cells, width, z = world["cells"], world["width"], world["readings"]
    col = int(world["watch"]["person"] // width)
    kinds = ["hit" if int(r // width) == col else "pass" if int(r // width) > col else None for r in z]
    assert kinds == ["hit"] * world["person_readings"] + ["pass"] * (len(z) - world["person_readings"])
    # Slider corners, the defaults, priors above p_hit (a hit lowers the cell), exact ties and a reading after 40.
    cases = [(h, a, r) for h in (0.51, 0.7, 0.99) for a in (0.01, 0.35, 0.5) for r in (0.05, 0.5, 0.95)]
    cases += [(0.7, 0.35, 0.85), (0.7, 0.35, 0.9), (0.7, 0.3, 0.5), (0.94, 0.06, 0.5), (0.7, 0.49, 0.5), (0.99, 0.41, 0.42)]
    for p_hit, p_pass, prior in cases:
        ratio = {"hit": exact_odds(p_hit) / exact_odds(prior), "pass": exact_odds(p_pass) / exact_odds(prior)}
        assert ratio["hit"] >= 1 or ratio["pass"] < 1  # a hit lowers the cell only if a pass lowers it too
        pass_step = float(log_odds(p_pass) - log_odds(prior))
        for n in (1, 2, 3, 4, 8, 20, len(z)):
            value, first_free = exact_odds(prior), None
            for t in range(1, n + 1):
                value *= ratio[kinds[t - 1]]
                if first_free is None and value < 1:
                    first_free = t
            got = person_cell_reading(map_corridor(cells, z[:n], width, p_hit, p_pass, prior), col, pass_step, len(z))
            if first_free is not None:
                assert got == ("free", first_free)
            elif ratio["pass"] >= 1:
                assert got == ("never", None)
            elif n < len(z):
                assert got == ("not yet", None)
            else:
                t = n
                while value >= 1:  # more passes after the last reading
                    value *= ratio["pass"]
                    t += 1
                assert got == ("after the run", t)


@app.function
def test_end_points_behind_the_wall_update_only_their_cells():
    # Sensor noise puts end points behind the wall cell [150, 160) cm. Find them with integer cell indices.
    world = corridor()
    cells, width, z = world["cells"], world["width"], world["readings"]
    wall_col = int(world["wall"] // width)
    behind = readings_reaching(z, cells[wall_col] + width)
    assert behind == [t + 1 for t in range(len(z)) if int(z[t] // width) > wall_col]
    assert readings_reaching(z, world["watch"]["behind"]) == []  # no beam reaches the cell at 200 cm
    for p_hit, p_pass, prior in ((0.7, 0.35, 0.5), (0.51, 0.01, 0.05), (0.99, 0.5, 0.95)):
        history = map_corridor(cells, z, width, p_hit, p_pass, prior)
        for i in range(wall_col + 1, len(cells)):
            changed = [t for t in range(1, len(z) + 1) if history[t, i] != history[t - 1, i]]
            assert changed == [t for t in behind if int(z[t - 1] // width) >= i]
        assert np.all(history[:, int(world["watch"]["behind"] // width)] == history[0, 0])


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
    # Exact ties: with p_pass = 1 - p_hit a pass term is minus a hit term. After j hits, j passes give l = 0 exactly,
    # so p = 0.5 and the cell is not free yet. The floats of l can end at -2e-16 there; j + 1 passes are right.
    assert passes_to_turn_free(0.0, -0.5) == 1
    for p_hit, p_pass in ((0.51, 0.49), (0.6, 0.4), (0.7, 0.3), (0.94, 0.06)):
        for j in (1, 3, 6):
            assert passes_to_turn_free(j * float(log_odds(p_hit)), float(log_odds(p_pass))) == j + 1


@app.function
def test_door_passes_match_the_plotted_run():
    # Independent route for the cell without the clamp: integers. With p(m) = 0.5 a hit multiplies the odds by 7/3
    # and a pass by 7/13. After nc hits and j passes the cell is free when 7^(nc + j) < 3^nc 13^j.
    setup = door_setup()
    assert (setup["p_hit"], setup["p_pass"], setup["prior"]) == (0.7, 0.35, 0.5)
    total, l0 = setup["readings"], float(log_odds(setup["prior"]))
    hit, miss = float(log_odds(setup["p_hit"])) - l0, float(log_odds(setup["p_pass"])) - l0
    for nc in (1, 20, 25, 26, 40, 44, 45, 50):
        steps = door_steps(nc, total, hit, miss)
        j = 1
        while 7 ** (nc + j) >= 3 ** nc * 13 ** j:
            j += 1
        assert passes_after_opening(run_filter(steps, l0), nc, miss) == (j, nc + j <= total)
        for l_min, l_max in ((-3.0, 4.0), (-10.0, 10.0), (-0.5, 0.5), (-3.0, 8.0), (-10.0, 9.3)):
            clamped = run_filter(steps, l0, l_min, l_max)
            k, shown = passes_after_opening(clamped, nc, miss)
            # The hits stop at l_max. Then k passes bring l below 0: k = floor(start / |pass|) + 1.
            assert k == math.floor(min(nc * math.log(7.0 / 3.0), l_max) / math.log(13.0 / 7.0)) + 1
            if shown:  # the plot shows the step from l >= 0 to l < 0 at reading nc + k
                assert nc + k <= total and clamped[nc + k] < 0.0 <= clamped[nc + k - 1]
            else:  # the run ends first, and the plotted l stays at or above 0
                assert nc + k > total and clamped[total] >= 0.0


@app.function
def test_majority_vote_is_the_sign_of_the_log_odds():
    # Independent route: Bayes rule over both states with the forward model p(yes | fact) = q, p(yes | not fact) = 1 - q.
    rng = np.random.default_rng(13)
    for q in (0.55, 0.7, 0.9):
        for n in (1, 2, 5, 8, 15):
            for _ in range(40):
                says = rng.random(n) < 0.6
                yes, no = int(says.sum()), int(n - says.sum())
                fact, other = 0.5 * q ** yes * (1 - q) ** no, 0.5 * (1 - q) ** yes * q ** no
                l = vote_log_odds(says, q)
                assert abs(float(prob_from_log_odds(l)) - fact / (fact + other)) < 1e-12
                assert abs(l - (yes - no) * math.log(q / (1 - q))) < 1e-9
                assert (l > 1e-9) == (yes > no) and (abs(l) < 1e-9) == (yes == no)
                assert abs(vote_log_odds(says[::-1], q) - l) < 1e-12              # the order of the views does not matter


@app.function
def test_majority_accuracy_matches_monte_carlo():
    # 200,000 seeded runs for each case. The standard error of a share is below 0.0012, so the 0.006 tolerance
    # is 5 standard errors (false failure below 1e-6 per case).
    rng = np.random.default_rng(14)
    for n, q in [(1, 0.7), (4, 0.7), (9, 0.7), (25, 0.6)]:
        right = (rng.random((200_000, n)) < q).sum(axis=1)
        wins = np.where(2 * right > n, 1.0, np.where(2 * right == n, 0.5, 0.0))
        assert abs(float(wins.mean()) - majority_accuracy(n, q)) < 0.006
    assert majority_accuracy(1, 0.7) == 0.7 and abs(majority_accuracy(3, 0.7) - (0.7 ** 3 + 3 * 0.7 ** 2 * 0.3)) < 1e-15


@app.function
def test_plurality_vote_is_the_map_label():
    # With K labels and errors spread evenly, the label with the most votes has the largest likelihood iff q > 1/K.
    # Independent route: the product of the per-view probabilities, label by label.
    rng = np.random.default_rng(15)
    for k_labels, q in [(3, 0.5), (5, 0.3), (13, 0.2), (4, 0.26)]:
        for _ in range(200):
            votes = rng.integers(0, k_labels, size=int(rng.integers(1, 12)))
            direct = np.array([np.prod([q if v == c else (1 - q) / (k_labels - 1) for v in votes]) for c in range(k_labels)])
            assert np.allclose(np.exp(label_log_likelihoods(votes, k_labels, q)), direct, rtol=1e-9, atol=0.0)
            counts = np.bincount(votes, minlength=k_labels)
            best = np.flatnonzero(np.isclose(direct, direct.max(), rtol=1e-9, atol=0.0))  # equal counts: equal up to rounding
            assert set(best) == set(np.flatnonzero(counts == counts.max()))
    # Below q = 1/K the rule turns over: the label with the fewest votes is the most likely.
    scores = label_log_likelihoods([0, 0, 0, 1], 3, 0.2)
    assert int(np.argmax(scores)) == 2


@app.function
def test_teach_back_answer_is_one_hit():
    # Exact odds with fractions: 3 hits and 2 passes with p_pass = 1 - p_hit leave one hit.
    from fractions import Fraction

    def exact_odds(q):
        return Fraction(round(10 * q), 10 - round(10 * q))  # the case holds 1 decimal

    case = teach_back_case()
    l0 = float(log_odds(case["prior"]))
    hit, miss = float(log_odds(case["p_hit"])) - l0, float(log_odds(case["p_pass"])) - l0
    l = closed_form_log_odds([hit] * case["hits"] + [miss] * case["passes"], l0)
    ratio_hit = exact_odds(case["p_hit"]) / exact_odds(case["prior"])
    ratio_pass = exact_odds(case["p_pass"]) / exact_odds(case["prior"])
    value = exact_odds(case["prior"]) * ratio_hit ** case["hits"] * ratio_pass ** case["passes"]
    assert value == exact_odds(case["p_hit"])  # one hit remains
    assert abs(float(prob_from_log_odds(l)) - float(value / (1 + value))) < 1e-12


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). No random numbers: no false failure.
    # One hit from the prior 0.5 with the likelihoods 0.8 and 0.3: the odds 1 times 8/3 give p = 0.73.
    assert abs(float(prob_from_log_odds(log_odds(0.5) + math.log(0.8 / 0.3))) - 0.73) < 0.005
    # Prior odds 1 to 4 (p = 0.2) times the ratio 8: posterior odds 2 to 1.
    assert abs(float(odds(prob_from_log_odds(log_odds(0.2) + math.log(8.0)))) - 2.0) < 1e-9
    assert abs(math.log(2.0) + math.log(8.0) - math.log(16.0)) < 1e-12
    assert log_odds(0.5) == 0.0 and abs(math.log(0.5) + 0.69) < 0.005
    # The step 1 from p = 0.5 moves p more than from p = 0.99.
    move = [float(prob_from_log_odds(log_odds(p) + 1.0)) - p for p in (0.5, 0.99)]
    assert move[0] > 10.0 * move[1] > 0.0
    # p_hit equal to the prior: a hit changes nothing.
    assert abs(float(update_log_odds(1.3, 0.3, 0.3)) - 1.3) < 1e-12
    # One hit weighs as much as 1.37 passes for p_hit = 0.7, p_pass = 0.35, p(m) = 0.5.
    hit, miss = float(log_odds(0.7)), float(log_odds(0.35))
    assert abs(hit - 0.85) < 0.005 and abs(miss + 0.62) < 0.005 and abs(hit / -miss - 1.37) < 0.005
    # The door cell: shuffled readings give the same final log odds without a clamp.
    steps = door_steps(20, 60, hit, miss)
    shuffled = steps[np.random.default_rng(3).permutation(len(steps))]
    assert abs(run_filter(shuffled, 0.0)[-1] - run_filter(steps, 0.0)[-1]) < 1e-11
    # Closed for 40 readings: l_max = 4 frees the cell after 7 passes; without it, 33.9 needs 55 passes, beyond the run.
    steps = door_steps(40, 60, hit, miss)
    assert passes_after_opening(run_filter(steps, 0.0, -3.0, 4.0), 40, miss) == (7, True)
    assert passes_after_opening(run_filter(steps, 0.0), 40, miss) == (55, False)
    assert abs(closed_form_log_odds(steps[:40], 0.0) - 33.9) < 0.05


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
    | Your scaffold for sheet 08 | [`mobile_robotics/sheet08_mapping/exercise.py`](../../mobile_robotics/sheet08_mapping/exercise.py) |
    | Log odds and the 1D map in our solution | [`mobile_robotics/sheet08_mapping/solution.py`](../../mobile_robotics/sheet08_mapping/solution.py) |
    | A clamped log-odds grid of the TurtleBot lab | [`isaac-sim/lime_lab/mapping.py`](../../isaac-sim/lime_lab/mapping.py) |
    | Camera views vote for the class of each 3D object (Task 5), after 2D masks with wrong labels (Task 10) | [`integrations/vlsplat/README.md`](../../integrations/vlsplat/README.md) |

    Notation: $m$ means "an obstacle fills the cell". The inverse sensor model $p(m \mid z_t)$ gives the belief from the prior and the one reading $z_t$.
    $l$ is the log odds of a cell, and $l_0$ is the log odds of the prior $p(m)$. $\log$ is the natural logarithm.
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
    ## 1. Log odds: a scale with no ends

    Each reading makes a cell more or less likely to be filled. How can the map pile up many readings?
    A probability $p$ lies between 0 and 1, so equal steps on it soon hit an end.
    The odds $p/(1-p)$ (T1) compare "filled" with "free" and lie between 0 and infinity.
    Their natural logarithm, the log odds, can take any real value: $l = \log \frac{p}{1-p}$.
    The logarithm also turns a product of odds into a sum (T3).
    The inverse is $p = 1 - \frac{1}{1 + e^{l}}$, and $p = 0.5$ gives $l = 0$ (Probabilistic Robotics, Section 4.2; Freiburg deck `12-occupancy-mapping` p29).
    On the log-odds scale one reading moves the belief by a fixed step $\Delta l$. On the probability scale the slope $dp/dl = p\,(1-p)$ is largest at $p = 0.5$.
    A step $\Delta l$ moves $p$ most when it runs from $l = -\Delta l/2$ to $l = \Delta l/2$. Towards $p = 0$ or $p = 1$ it moves $p$ less and less.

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
                While you drag, the dashed gray arrow shows the step from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return belief_l, belief_next


@app.cell(hide_code=True)
def _(belief_l, belief_next, mo, scale):
    _p, _dl = scale.values["p"], scale.values["dl"]
    _p_star, _jump_star = largest_move(_dl)
    _three = float(prob_from_log_odds(math.log(3.0)))
    mo.md(rf"""
    **Analogy.** Odds of three to one in favour of rain mean $p = {_three:.2f}$. Each new fact multiplies the odds.
    Log odds turn each multiplication into an addition, as decibels do for sound power.

    **Do.** Predict first, then drag to check:

    1. Drag $p$ to 0.50. What is $l$?
    2. Compare $p = 0.90$ with $p = 0.10$. How do their log odds relate?
    3. Keep a positive $\Delta l$ and drag $p$ from 0.50 towards 0.99. Does the jump of $p$ grow or shrink?

    **Observe.** The odds are now ${float(odds(_p)):.2f}$ to 1 in favour of "filled". The step multiplies them by
    $e^{{\Delta l}} = {float(odds(belief_next) / odds(_p)):.2f}$ and moves $p$ by ${round(belief_next - _p, 3) + 0.0:+.3f}$.
    The same step moves $p$ most from $p = {_p_star:.3f}$, by ${round(_jump_star, 3) + 0.0:+.3f}$.
    The slope $dp/dl = p\,(1-p)$ is ${float(slope_dp_dl(belief_l)):.3f}$ here. Its largest value is ${float(slope_dp_dl(0.0)):.3f}$, at $p = 0.5$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_scale = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_scale])
    return (check_scale,)


@app.cell(hide_code=True)
def _(check_scale, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_scale.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _world = corridor()
    mo.md(rf"""
    ## 2. One addition per reading

    Each reading touches many cells, so the update of one cell should be cheap. How cheap can Bayes rule (T2) get?
    The robot updates each cell on its own. A reading $z_t$ ends in one cell: a hit. The beam crosses the cells before it: a pass.
    Cells behind the end point get no update. The inverse sensor model gives $p_{{\text{{hit}}}} = p(m \mid \text{{hit}})$ and $p_{{\text{{pass}}}} = p(m \mid \text{{pass}})$.
    Bayes rule multiplies the odds of a cell by one factor per reading. On the log-odds scale of section 1, that factor becomes a term (T3).
    So Bayes rule becomes one addition per cell (Probabilistic Robotics, Table 9.1; deck `12-occupancy-mapping` p30 and p31):

    $$l_t = l_{{t-1}} + \text{{inv\_sensor}}(z_t) - l_0, \qquad \text{{inv\_sensor}}(z_t) = \log\frac{{p(m \mid z_t)}}{{1 - p(m \mid z_t)}}, \qquad l_0 = \log\frac{{p(m)}}{{1 - p(m)}}.$$

    The term $-l_0$ removes the prior, because $p(m \mid z_t)$ already holds it.
    So a hit raises a cell only if $p_{{\text{{hit}}}} > p(m)$, and a pass lowers it only if $p_{{\text{{pass}}}} < p(m)$.
    The same sum also fuses an object label from many camera views (last derivation).
    The corridor below has {len(_world["cells"])} cells of {_world["width"]:.0f} cm.
    The robot stands at {_world["robot"]:.0f} cm, and its beam points along the corridor. A wall stands at {_world["wall"]:.0f} cm.
    A person stands in the beam at {_world["person"]:.0f} cm for the first {_world["person_readings"]} readings, then leaves.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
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
                "n": {"value": 6, "min_value": 1, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
                "phit": {"value": 0.7, "min_value": 0.51, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "ppass": {"value": 0.35, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
                "prior": {"value": 0.5, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": WEIGHT},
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
            y: { domain: [0, 1.12], ticks: [0, 0.25, 0.5, 0.75, 1], tickFormat: ".2~f", grid: true, label: "p(occupied)" },
            marks: [
                Plot.rectY(bars.filter(d => d.seen), { x1: "x1", x2: "x2", y: "p", fill: "#246bce", fillOpacity: 0.85, insetLeft: 1, insetRight: 1 }),
                Plot.rectY(bars.filter(d => !d.seen), { x1: "x1", x2: "x2", y: "p", fill: "#246bce", fillOpacity: 0.2, insetLeft: 1, insetRight: 1 }),
                Plot.line(before, { x: "x", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([prior], { stroke: "#a23b78", strokeWidth: 3, strokeOpacity: 0.7 }),
                Plot.ruleY([0.5], { stroke: "#222222", strokeWidth: 1 }),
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
                Plot.ruleY([l0], { stroke: "#a23b78", strokeWidth: 3, strokeOpacity: 0.7 }),
                Plot.ruleY([0], { stroke: "#222222", strokeWidth: 1 }),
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
                Teal ticks at the top: the readings. Gray lines: the wall and the person. Magenta: the prior.
                Black: $p = 0.5$, so $l = 0$. Below the black line a cell is free.
                While you drag, the dashed gray outline shows the map from before the drag. Right: the log odds of three cells.
                Each dot shows the log odds after reading $t$, and the dot at $t = 0$ shows $l_0$.
                A flat segment means that the reading left the cell unchanged.
                """
            ),
        ],
        gap=0.6,
    )
    return history, world


@app.cell(hide_code=True)
def _(history, mo, sensor, world):
    _v = sensor.values
    _n, _w, _z = int(_v["n"]), world["width"], world["readings"]
    _l0 = float(log_odds(_v["prior"]))
    _hit, _pass = float(log_odds(_v["phit"])) - _l0, float(log_odds(_v["ppass"])) - _l0
    _col = {k: int(x // _w) for k, x in world["watch"].items()}
    _p = {k: float(prob_from_log_odds(history[-1, c])) for k, c in _col.items()}
    # The sign of each step compares p(m | z) with p(m). Say so when the sliders break p_pass < p(m) < p_hit.
    _order = ""
    if _hit < 0.0:
        _order += r"Here $p_{\text{hit}} < p(m)$, so a hit lowers a cell. "
    elif _hit == 0.0:
        _order += r"Here $p_{\text{hit}} = p(m)$, so a hit leaves a cell unchanged. "
    if _pass > 0.0:
        _order += r"Here $p_{\text{pass}} > p(m)$, so a pass raises a cell. "
    elif _pass == 0.0:
        _order += r"Here $p_{\text{pass}} = p(m)$, so a pass leaves a cell unchanged. "
    _kind, _t = person_cell_reading(history, _col["person"], _pass, len(_z))
    # How many passes cancel one hit: the cell holds a weighted vote of its readings (derivation on labels).
    _vote = ""
    if _hit > 0.0 > _pass:
        if abs(_hit + _pass) < 1e-9 and abs(_l0) < 1e-9:
            _vote = r"A hit and a pass weigh the same, and $l_0 = 0$. So the sign of $l$ is a plain majority vote."
        else:
            _vote = f"One hit weighs as much as {_hit / -_pass:.2f} passes."
    if _kind == "free":
        _person = f"It turned free after reading {_t}."
        if _t <= world["person_readings"]:
            _person += " The person still stood there."
    elif _kind == "never":
        _person = "It never turns free, because a pass does not lower it."
    elif _kind == "not yet":
        _person = "It is not free yet."
    else:
        _person = f"It is still not free after all {len(_z)} readings. More passes would free it after reading {_t}."
    _wall_end = float(world["cells"][_col["wall"]] + _w)
    _behind = readings_reaching(_z[:_n], _wall_end)
    _noise = ""
    if _behind:
        _hit_cells = sorted({float(world["cells"][int(_z[t - 1] // _w)]) for t in _behind})
        _which = ", ".join(f"{c:.0f}" for c in _hit_cells)
        _noise = (f"Sensor noise puts {len(_behind)} of the {_n} end points behind the wall cell. "
                  + (f"So the cell at {_which} cm gets hits" if len(_hit_cells) == 1 else f"So the cells at {_which} cm get hits")
                  + ", and the wall cell gets passes.")
    _far = readings_reaching(_z[:_n], world["watch"]["behind"])
    if _far:
        _far_text = (f"{len(_far)} readings reach the cell at {world['watch']['behind']:.0f} cm. "
                     f"It holds $p = {_p['behind']:.3f}$.")
    else:
        _far_text = (f"No reading reaches the cell at {world['watch']['behind']:.0f} cm. "
                     f"It keeps the prior, $p = {_p['behind']:.2f}$.")
    mo.md(rf"""
    **Analogy.** Each cell keeps a tally. With $p_{{\text{{pass}}}} < p(m) < p_{{\text{{hit}}}}$, a hit adds points and a pass takes points away.
    A cell behind the end point gets no entry from that reading. A cell that no reading reaches keeps its start value.

    **Do.** Predict first, then drag to check:

    1. Drag $n$ down to {world["person_readings"]}. Which cells has the robot seen, and which still hold the prior?
    2. The person leaves after reading {world["person_readings"]}. After which reading does the person's cell turn free ($p < 0.5$)?
    3. Set $p_{{\text{{pass}}}}$ equal to the prior $p(m)$. Do the passed cells still move?

    **Observe.** Each pass adds $\text{{inv\_sensor}} - l_0 = {_pass:+.3f}$, and each hit adds ${_hit:+.3f}$. {_vote} {_order}
    After {_n} readings the free cell at {world["watch"]["free"]:.0f} cm holds $l = {float(history[-1, _col["free"]]):.2f}$, so $p = {_p["free"]:.3f}$.
    The wall cell holds $p = {_p["wall"]:.3f}$. The person's cell holds $p = {_p["person"]:.3f}$. {_person}
    {_noise} {_far_text}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_update = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_update])
    return (check_update,)


@app.cell(hide_code=True)
def _(check_update, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_update.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _door = door_setup()
    mo.md(rf"""
    ## 3. The order of the readings, and the clamp

    Does the order of the readings change the map? Section 2 makes each update one addition.
    Without a clamp, unroll the update from $l_0$: $l_T = l_0 + \sum_{{t=1}}^{{T}}\big(\text{{inv\_sensor}}(z_t) - l_0\big)$.
    A sum does not depend on the order of its terms (T4). So every order of the readings gives the same map (sheet 08, Ex 3).
    OctoMap clamps $l$ to a band $[l_{{\min}}, l_{{\max}}]$ after each update (Hornung et al., Autonomous Robots 2013).
    The TurtleBot lab does the same in `isaac-sim/lime_lab/mapping.py` (`OccupancyGrid2D.integrate_scan`).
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
                r"\begin{aligned}"
                r"l_t &= \min\big(\max(l_{t-1} + \text{inv\_sensor}(z_t) - l_0,\ \note{lonote}{\tangle{lmin}}),\ \note{hinote}{\tangle{lmax}}\big) \\"
                r"& \text{door closed for } t \le \note{cnote}{\tangle{nclosed}}"
                r"\end{aligned}"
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
    _hit = float(log_odds(_door["p_hit"])) - door_l0
    door_pass = float(log_odds(_door["p_pass"])) - door_l0
    door_forward = door_steps(_nc, _total, _hit, door_pass)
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
            color: { legend: true, domain: ["no clamp", "clamp"], range: ["#75a7ff", "#246bce"] },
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
                Light blue: no clamp. Blue: with the clamp. Purple band: $[l_{{\min}}, l_{{\max}}]$. Black: $l = 0$.
                The thin gray line marks the change of the door.
                """
            ),
        ],
        gap=0.6,
    )
    return door_forward, door_l0, door_pass, door_runs


@app.cell(hide_code=True)
def _(clamp, door_forward, door_l0, door_pass, door_runs, mo):
    _v = clamp.values
    _nc = int(_v["nclosed"])

    def _passes_text(label, run):
        _k, _shown = passes_after_opening(run, _nc, door_pass)
        if _shown:
            return f"{label}, the cell turns free after {_k} of them."
        return f"{label}, the cell does not turn free in the run. It would need {_k} passes."

    mo.md(rf"""
    **Analogy.** A tally counter with a stop at each end. Without stops, the same votes give the same total in any order.
    With stops, votes past a stop get lost, so the last votes win.

    **Do.** Predict first, then drag to check:

    1. Do the two light-blue lines end at the same value for every closed time? Drag the closed time to check.
    2. Drag the closed time from 20 to 40. How does the number of passes that clear the cell change, with and without the clamp?
    3. Raise $l_{{\max}}$ to 8. Does the clamped map follow the open door faster or slower?

    **Observe.** Without the clamp both orders end at $l = {closed_form_log_odds(door_forward, door_l0):.2f}$, the sum of all terms.
    With the clamp the real order ends at ${float(door_runs["real"][1][-1]):.2f}$ and the reverse order at ${float(door_runs["reverse"][1][-1]):.2f}$.
    In the real order {len(door_forward) - _nc} passes follow when the door opens. {_passes_text("With the clamp", door_runs["real"][1])}
    {_passes_text("Without the clamp", door_runs["real"][0])}
    The clamp also keeps $p$ between ${prob_text(prob_from_log_odds(_v["lmin"]))}$ and ${prob_text(prob_from_log_odds(_v["lmax"]))}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_order = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_order])
    return (check_order,)


@app.cell(hide_code=True)
def _(check_order, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_order.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _votes = vote_setup()
    _q, _views = _votes["q"], _votes["views"]
    _shares = [f"{100.0 * majority_accuracy(n, _q):.1f} %" for n in _views[1:]]
    _shares = ", ".join(_shares[:-1]) + " and " + _shares[-1]
    mo.accordion(
        {
            "Derivation: Bayes rule becomes one addition": mo.md(r"""
            Why look at one cell? Each cell gets its own update, so one cell shows the whole rule.
            Take one cell. Assume that the readings are independent, given the state of the cell.
            This holds only given the whole map, not given one cell. Grid mapping uses it anyway (deck `12-occupancy-mapping` p19).
            Grid mapping also treats the cells as independent of each other, which is not true either (p17). Bayes rule then gives

            $$p(m \mid z_{1:t}) = \frac{p(z_t \mid m)\, p(m \mid z_{1:t-1})}{p(z_t \mid z_{1:t-1})}.$$

            Bayes rule turns the forward model into the inverse model: $p(z_t \mid m) = p(m \mid z_t)\, p(z_t) / p(m)$. Insert it:

            $$p(m \mid z_{1:t}) = \frac{p(m \mid z_t)\, p(z_t)\, p(m \mid z_{1:t-1})}{p(m)\, p(z_t \mid z_{1:t-1})}.$$

            Why divide? The terms $p(z_t)$ and $p(z_t \mid z_{1:t-1})$ are unknown, and a ratio of two lines cancels them.
            Write the same line for $\neg m$ and divide. The unknown terms $p(z_t)$ and $p(z_t \mid z_{1:t-1})$ cancel:

            $$\frac{p(m \mid z_{1:t})}{p(\neg m \mid z_{1:t})} = \frac{p(m \mid z_t)}{p(\neg m \mid z_t)} \cdot \frac{p(m \mid z_{1:t-1})}{p(\neg m \mid z_{1:t-1})} \cdot \frac{p(\neg m)}{p(m)}.$$

            Why the logarithm? It turns this product of three factors into a sum (T3).
            Take the logarithm: $l_t = \text{inv\_sensor}(z_t) + l_{t-1} - l_0$ (Probabilistic Robotics, Section 4.2; deck `12-occupancy-mapping` p18 to p30).
            `test_update_equals_bayes_by_enumeration` compares the filter with Bayes rule over both states of the cell.
            `test_monte_carlo_frequency_matches_the_filter` compares it with 400,000 simulated cells.
            `test_person_cell_reading_matches_exact_odds` compares the person's cell of section 2 with exact odds.
            """),
            "Derivation: back to the probability, the slope and the largest move": mo.md(rf"""
            Why go back to $p$? The plots and the test for a free cell, $p < 0.5$, use probabilities.
            Take the exponential of $l = \log(p/(1-p))$ and solve for $p$:

            $$e^{{l}} = \frac{{p}}{{1-p}} \quad\Longrightarrow\quad p = \frac{{e^{{l}}}}{{1 + e^{{l}}}} = 1 - \frac{{1}}{{1 + e^{{l}}}}.$$

            Differentiate the middle form with the quotient rule:

            $$\frac{{dp}}{{dl}} = \frac{{e^{{l}}\,(1 + e^{{l}}) - e^{{l}}\,e^{{l}}}}{{(1 + e^{{l}})^2}} = \frac{{e^{{l}}}}{{(1 + e^{{l}})^2}} = p\,(1-p).$$

            The slope peaks at $p = 0.5$ with the value ${float(slope_dp_dl(0.0)):.2f}$. So one unit of log odds moves $p$ by a quarter at most.
            A finite step $\Delta l$ moves $p$ by $f(l) = p(l + \Delta l) - p(l)$, with $f'(l) = p'(l + \Delta l) - p'(l)$.
            The slope $p'$ is even and falls with $|l|$. So $f'(l) = 0$ where $l + \Delta l = -l$, that is at $l = -\Delta l/2$.
            There the move is $p(\Delta l/2) - p(-\Delta l/2) = 2\,p(\Delta l/2) - 1$, because $p(-l) = 1 - p(l)$.
            `test_log_odds_textbook_values_and_inverse`, `test_slope_matches_a_finite_difference` and `test_largest_move_of_a_step_matches_a_grid_search` check these lines.
            """),
            "Derivation: the order, the clamp and the passes that clear a cell": mo.md(r"""
            Why unroll? A plain sum shows at once what the order can change (T4).
            Unroll the recursion from $l_0$: $l_T = l_0 + \sum_{t=1}^{T}\big(\text{inv\_sensor}(z_t) - l_0\big)$.
            A swap of two readings swaps two terms of the sum. Any order is a chain of swaps, so every order gives the same $l_T$.
            The proof needs two conditions. Each term depends only on its own reading. Nothing changes $l$ between two updates.
            The clamp $l_t = \min\big(\max(l_{t-1} + \text{inv\_sensor}(z_t) - l_0,\ l_{\min}),\ l_{\max}\big)$ breaks the second condition.

            Why count passes? They tell how fast a cell that has cleared shows up as free (section 3).
            A pass adds the step $s < 0$. A cell at $l \ge 0$ turns free ($l < 0$) after $\lfloor l / |s| \rfloor + 1$ passes.
            If $l = j\,|s|$ exactly, $j$ passes bring the cell to $l = 0$ and $p = 0.5$: not free yet. The formula gives $j + 1$.
            Floats can turn that exact 0 into a tiny negative number. So the code counts a cell as free only when $l < -\varepsilon$, for a tiny $\varepsilon$.
            `test_every_order_gives_the_same_map`, `test_clamp_makes_the_order_matter`, `test_passes_to_turn_free_matches_a_loop` and `test_door_passes_match_the_plotted_run` check these claims.
            """),
            "Derivation: camera views that vote on a label are one log-odds sum": mo.md(rf"""
            Why labels? The update of section 2 needs only a yes-or-no fact per cell.
            A cell can hold any yes-or-no fact, not only "an obstacle fills me". An example is "this 3D object is a chair".
            Each camera view that sees the object is then one reading: its 2D mask says yes or no.
            Mask models make mistakes, so two views of one object can disagree.
            Say that each view is right with the probability $q > 0.5$, independent of the other views, and that $p(m) = 0.5$.
            Then $l_0 = 0$, and the inverse sensor model gives $\pm\log\big(q/(1 - q)\big)$ for a yes or a no:

            $$l_T = (n_{{\text{{yes}}}} - n_{{\text{{no}}}})\,\log\frac{{q}}{{1 - q}}.$$

            The sign of $l_T$ is the majority vote, and the order of the views does not matter (section 3).
            A view that sees too little of the object casts no vote, like a cell behind the end point.
            With $q = {_q:g}$, one view is right {100.0 * majority_accuracy(1, _q):.0f} % of the time.
            A majority of {", ".join(str(n) for n in _views[1:-1])} and {_views[-1]} views is right {_shares} of the time, in this order.
            Views with different $q_t$ give a weighted vote, with the weight $\log\big(q_t/(1 - q_t)\big)$ for view $t$.
            With $K$ labels, let each view spread its errors evenly over the $K - 1$ wrong labels.
            Then the label with the most votes is the most likely one whenever $q > 1/K$.
            Views of one object are not independent: one mask model repeats its mistakes (Task 10 of `integrations/vlsplat/README.md`).
            Then the sum is too sure, as in a grid that treats its readings as independent.
            `test_majority_vote_is_the_sign_of_the_log_odds`, `test_majority_accuracy_matches_monte_carlo` and `test_plurality_vote_is_the_map_label` check these claims.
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
            and {_passes} passes with $p_{{\text{{pass}}}} = {_p_pass:.1f}$. What is its probability now, and why?
            Does the order of the readings matter? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    With $p(m) = {_prior:.1f}$ the prior term is $l_0 = {_l0 + 0.0:.0f}$.
                    A pass adds $\log({_p_pass:.1f}/{1 - _p_pass:.1f}) = {_pass:+.3f}$. That is minus the term of a hit, ${_hit:+.3f}$.
                    So {_passes} passes cancel {_passes} hits, and {_hits - _passes} hit remains: $l = {_l:.3f}$.
                    So $p = {float(prob_from_log_odds(_l)):.3f}$, which is $p_{{\text{{hit}}}}$ itself.
                    The order does not matter: the log odds are a sum, and no clamp acts.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 to 3 and the first and third derivations.
            Then read Probabilistic Robotics by Thrun, Burgard and Fox, Sections 4.2 and 9.2.
            The Freiburg deck `12-occupancy-mapping` covers the same steps on p27 to p31 (private copy).
            Sheet 08 Ex 2 runs the same update with a wider inverse model. Ex 3 proves the order result.
            For labels in place of obstacles, read the last derivation. Then read Task 5 of `integrations/vlsplat/README.md`.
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
