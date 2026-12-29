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
def wall_effect(x0, k, p_stay, p_two, n=20):
    """How far the end wall moves the mean and the variance after k moves from cell x0.

    'none': no sequence of moves reaches the end wall. 'tiny': some do, but the mean with 2 decimals and the variance
    with 4 decimals, as section 1 prints them, still equal the free-space values. 'visible': the printed values differ.
    """
    if not reaches_wall(x0, k, p_stay, p_two, n):
        return "none"
    mean, var = belief_moments(predict_k_times(x0, k, p_stay, p_two, n)[-1])
    free_mean, free_var = free_moments(x0, k, p_stay, p_two)
    same = f"{mean:.2f}" == f"{free_mean:.2f}" and f"{var:.4f}" == f"{free_var:.4f}"
    return "tiny" if same else "visible"


@app.function
def percent_text(p):
    """A share as a percentage with one decimal. Below 0.05 % the text says so, instead of 0.0 %."""
    return f"{100.0 * float(p):.1f} %" if p >= 0.0005 else "less than 0.05 %"


@app.function
def likelihood(z, door, hit, false_alarm):
    """p(z | x) for each cell: a door cell reads z = 1 with the hit rate, a plain cell with the false-alarm rate."""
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
    """Fixed numbers of section 3: slip probabilities, hit rate, start value of the false-alarm rate, longest run.

    found_share: the robot has found its cell once this share of the belief lies within two cells of the true cell.
    """
    return {"p_stay": 0.1, "p_two": 0.1, "hit": 0.9, "f_start": 0.1, "t_max": 16, "found_share": 0.5}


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
def loop_run(start, steps, false_alarm):
    """Section 3: the simulated robot on the ring and the filter from a flat start. Returns (cells, readings, beliefs).

    The random numbers do not depend on `steps`, so the first T steps of a longer run are the run of T steps.
    """
    n, door = corridor()
    m = loop_model()
    cells, readings = simulate_robot(start, steps, false_alarm)
    beliefs, _ = run_filter(np.full(n, 1.0 / n), readings, m["p_stay"], m["p_two"], m["hit"], false_alarm, door,
                            ring=True)
    return cells, readings, beliefs


@app.function
def effective_cells(bel):
    """Effective number of cells 1 / sum_x bel(x)^2: n for a flat belief over n cells, 1 for a sure belief.

    For normalized weights this is the effective sample size of Kish (1965), also deck 15-slam-gridrbpf p34.
    """
    bel = np.asarray(bel, dtype=float)
    return 1.0 / float(np.sum(bel**2))


@app.function
def near_truth(bel, cell, radius=2):
    """Belief within `radius` cells of `cell` on the ring."""
    n = len(bel)
    return float(sum(bel[(cell + d) % n] for d in range(-radius, radius + 1)))


@app.function
def tied_cells(bel, rtol=1e-9):
    """Cells whose belief lies within a relative rtol of the largest belief: one cell, or all cells that tie.

    The tolerance keeps an exact tie a tie in spite of round-off.
    """
    bel = np.asarray(bel, dtype=float)
    return [int(c) for c in np.flatnonzero(bel >= bel.max() * (1.0 - rtol))]


@app.function
def first_step_near(beliefs, cells, share, radius=2):
    """First step t at which at least `share` of the belief lies within `radius` cells of the true cell, else None."""
    for t, (bel, cell) in enumerate(zip(beliefs, cells)):
        if near_truth(bel, int(cell), radius) >= share:
            return t
    return None


@app.function
def loop_events(cells, readings, beliefs):
    """Steps t >= 1 of a run where the effective number of cells rises, the reading is wrong, or the robot slips."""
    n, door = corridor()
    eff = [effective_cells(b) for b in beliefs]
    steps = range(1, len(readings) + 1)
    moved = {t: (int(cells[t]) - int(cells[t - 1])) % n for t in steps}
    return {
        "rises": [t for t in steps if eff[t] > eff[t - 1] * (1.0 + 1e-12)],
        "false_alarms": [t for t in steps if readings[t - 1] == 1 and not door[cells[t]]],
        "misses": [t for t in steps if readings[t - 1] == 0 and door[cells[t]]],
        "stays": [t for t in steps if moved[t] == 0],
        "jumps": [t for t in steps if moved[t] == 2],
    }


@app.function
def number_list(items):
    """Numbers as text for a sentence: '4', '4 and 9' or '4, 9 and 10'."""
    words = [str(int(i)) for i in items]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


@app.function
def most_likely_text(bel):
    """The sentence on the most likely cell of a belief in the corridor. If several cells tie, it names all of them."""
    _, door = corridor()
    cells = tied_cells(bel)
    share = f"{float(np.max(bel)) * 100:.0f} %"
    if len(cells) == 1:
        return f"Its most likely cell is {cells[0]}, with {share}."
    if cells == [int(c) for c in np.flatnonzero(door)]:
        group = f"The {len(cells)} door cells"
    elif cells == [int(c) for c in np.flatnonzero(~door)]:
        group = f"The {len(cells)} plain cells"
    else:
        group = f"Cells {number_list(cells)}"
    return f"{group} tie as the most likely cells, with {share} each."


@app.function
def events_text(events):
    """Sentences on the events of a run (see loop_events): where the orange curve rises, wrong readings, slips."""

    def at(steps):
        return ("step " if len(steps) == 1 else "steps ") + number_list(steps)

    e = events
    out = [f"The orange curve rises at {at(e['rises'])}." if e["rises"] else "The orange curve never rises."]
    if e["false_alarms"]:
        what = "a false alarm" if len(e["false_alarms"]) == 1 else "false alarms"
        out.append(f"The sensor gives {what} at {at(e['false_alarms'])}.")
    if e["misses"]:
        what = "a door" if len(e["misses"]) == 1 else "doors"
        out.append(f"The sensor misses {what} at {at(e['misses'])}.")
    if e["false_alarms"] or e["misses"]:
        out.append("A wrong reading pulls belief towards the wrong cells.")
    else:
        out.append("Every reading is right.")
    slips = ([f"stays put at {at(e['stays'])}"] if e["stays"] else []) + (
        [f"moves two cells at {at(e['jumps'])}"] if e["jumps"] else [])
    out.append("The robot " + " and ".join(slips) + "." if slips else "The robot never slips.")
    return " ".join(out)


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
         "bel(x) = eta p(z | x) bel_bar(x). eta = 1 / $\\sum_{x}$ p(z | x) bel_bar(x) = 1 / p(z). It rescales the sum to 1."),
        ("Away from the end wall, how do the mean and the variance of the belief change over k moves?",
         "The mean moves by k E[S], and the variance grows by k Var[S]. Independent move lengths S add their means "
         "and their variances. From a sure start in x0 this gives x0 + k E[S] and k Var[S]."),
        ("When does a reading leave the belief unchanged?",
         "When p(z | x) is the same in every cell that holds belief. "
         "Example: a door sensor whose hit rate equals its false-alarm rate."),
        ("Why can a histogram filter hold two hypotheses at once, and a Kalman filter not?",
         "The histogram stores one probability per cell, so any shape fits, also two peaks. "
         "A Kalman filter keeps one Gaussian, and a Gaussian has one peak."),
        ("What does the end wall of sheet 06 do to the belief?",
         "A move past the last cell ends in the last cell. Belief piles up there. "
         "The mean and the variance stay at or below the free-space values."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Total probability: sum the ways",
         r"The law of total probability: $p(x) = \sum_{x'} p(x \mid x')\, p(x')$, a sum over all $x'$."),
        ("T2", "Bayes: multiply the evidence",
         "Bayes rule: the updated belief is the prior times the likelihood, scaled to sum 1."),
        ("T3", "Markov: only the last cell counts",
         "In this model the next cell depends only on the last cell and the move, a reading only on the current cell."),
        ("T4", "Independent variances add",
         "The variance of a sum of independent random variables is the sum of their variances."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Predict: shift and blur", ["T1", "T3"]),
        ("V", "Each move adds variance", ["P", "T4"]),
        ("U", "Update: reweight, then rescale", ["T2", "T3"]),
        ("L", "Loop: the robot finds its cell", ["V", "U"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two cells hold belief 0.5 each. A reading is 0.9 likely in cell A and 0.1 likely in cell B. "
         "What is the new belief in A?",
         "0.9", ["0.45", "0.5", "0.1"],
         r"Bayes rule multiplies prior and likelihood: $0.45$ for A and $0.05$ for B. "
         r"Rescaled to the sum 1, cell A gets $0.45/0.5 = 0.9$. The answer 0.45 forgets to rescale. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        ("footing", "Cell 3 holds 0.6 and cell 4 holds 0.4. A move goes one cell with 0.5 and stays with 0.5. "
         "What is the belief in cell 4 after the move?",
         "0.5", ["0.2", "0.3", "0.4"],
         r"Two ways lead to cell 4: from cell 3 by one cell ($0.6 \cdot 0.5 = 0.3$), and from cell 4 by staying ($0.4 \cdot 0.5 = 0.2$). "
         "The law of total probability adds the ways. The answer 0.2 counts only the robot that stays. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1: its normalizer is such a sum."),
        ("footing", "Two independent moves have a variance of 0.5 cells² each. What is the variance of their sum?",
         "1 cell²", ["0.5 cells²", "2 cells²", "0.25 cells²"],
         r"Variances of independent terms add: $0.5 + 0.5 = 1$. "
         "The answer 2 adds the standard deviations and then squares the sum. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        (1, "You set $p_{0}$ = $p_{2}$ = 0. Where is the belief after 4 moves from cell 3?",
         "All of it in cell 7", ["Spread around cell 7", "Spread over cells 3 to 7"],
         r"Without slip every move has the length 1, so $\operatorname{Var}[S] = 0$ and the belief stays one spike. "
         "It moves 4 cells, from 3 to 7. The answers with a spread assume that every move blurs. Only slip blurs."),
        (1, "The start cell sits near the end wall. How does the variance after k moves compare with k Var[S]?",
         "It stays at or below k Var[S]", ["It rises above k Var[S]", "It stays exactly k Var[S]"],
         r"The wall clips each cell to $\min(x, N-1)$. A clip never moves two values apart, so it cannot raise the variance "
         "(second derivation). The answer 'exactly' ignores the moves that end at the wall."),
        (2, "The hit rate h equals the false-alarm rate f. What does a reading do to the belief?",
         "It leaves the belief as it is", ["It moves belief to the door cells", "It moves belief to the plain cells"],
         r"Every cell then explains the reading equally well. Bayes rule (T2) multiplies all cells by one factor, "
         r"and $\eta$ undoes it. The answer 'to the door cells' takes $z = 1$ as proof of a door, whatever the rates."),
        (2, "h = 0.8 and f = 0.1. The robot reads z = 0. By which factor does the update multiply the odds door : plain?",
         "2/9", ["8", "1/8", "9/2"],
         r"For $z = 0$ the likelihoods are $1 - h = 0.2$ for a door and $1 - f = 0.9$ for a plain cell. "
         r"Their ratio is $0.2/0.9 = 2/9$. The answer 8 uses the likelihoods of $z = 1$."),
        (3, "From the flat start, the first reading is z = 1. Which cells hold the most belief after it?",
         "All door cells, tied", ["The true cell alone", "All plain cells, tied"],
         "A move on the ring keeps the flat belief flat. The reading then gives one weight to all door cells "
         "and a smaller one to all plain cells. One reading cannot tell two doors apart. "
         "The answer 'the true cell alone' expects one reading to locate the robot."),
        (3, "On the ring, the filter predicts without a reading. How does the effective number of cells change?",
         "It rises or stays the same", ["It falls or stays the same", "It stays exactly the same"],
         r"On the ring, Jensen's inequality gives $\sum_x \overline{bel}(x)^2 \le \sum_x bel(x)^2$ for every belief. "
         "A move can only blur. Only a reading can lower the effective number of cells. "
         "The answer 'it falls' mixes up the move with the update."),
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
    # The standard error of a cell frequency is sqrt(p (1 - p) / n) <= sqrt(0.25 / n) = 0.0011.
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
def test_end_wall_never_raises_the_mean_or_the_variance():
    # The clip min(x, N - 1) never raises a value and never moves two values apart. Var[Y] = E[(Y - Y')^2] / 2
    # for two independent copies, so the histogram moments stay at or below the free-space moments.
    # This holds for every start cell and number of moves; without a reachable end wall the moments are equal.
    for p_stay, p_two in [(0.25, 0.25), (0.0, 0.5), (0.5, 0.0), (0.15, 0.35), (0.0, 0.05), (0.5, 0.5)]:
        for x0 in range(20):
            beliefs = predict_k_times(x0, 12, p_stay, p_two)
            for k in range(1, 13):
                mean, var = belief_moments(beliefs[k])
                free_mean, free_var = free_moments(x0, k, p_stay, p_two)
                assert mean <= free_mean + 1e-12 and var <= free_var + 1e-12
                if not reaches_wall(x0, k, p_stay, p_two):
                    assert abs(mean - free_mean) < 1e-12 and abs(var - free_var) < 1e-12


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
    # The standard error of a frequency is sqrt(p (1 - p) / count) <= sqrt(0.25 / count).
    # With 5 standard errors in 21 checks, a correct update fails with a probability below 2e-5.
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
    # The reference prior(x) p(z1 | x) p(z2 | x) / sum uses neither likelihood() nor update(),
    # so an update with a wrong normalizer fails this test.
    n, door = corridor()
    prior = two_hypotheses_prior(n)
    a, b = likelihood(1, door, 0.8, 0.1), likelihood(0, door, 0.6, 0.3)
    ab = update(update(prior, a)[0], b)[0]
    ba = update(update(prior, b)[0], a)[0]
    joint = prior * np.where(door, 0.8, 0.1) * np.where(door, 1.0 - 0.6, 1.0 - 0.3)
    assert abs(ab.sum() - 1.0) < 1e-12
    assert np.allclose(ab, joint / joint.sum(), rtol=0.0, atol=1e-12)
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


@app.function
def test_a_move_on_the_ring_never_lowers_the_effective_number():
    # On the ring each row and each column of the move matrix sums to 1. Jensen's inequality then gives
    # sum_x bel_bar(x)^2 <= sum_x bel(x)^2. The inequality holds for every belief, so this seeded test cannot fail by chance.
    rng = np.random.default_rng(3)
    m = loop_model()
    for _ in range(200):
        bel = rng.dirichlet(np.full(20, 0.3))
        assert effective_cells(predict(bel, m["p_stay"], m["p_two"], ring=True)) >= effective_cells(bel) * (1.0 - 1e-12)


@app.function
def test_first_reading_ties_the_cells_of_one_kind():
    # From the flat start a move on the ring keeps the belief flat, up to round-off. One reading then gives one value
    # to all door cells and another to all plain cells. With h > f the door cells tie after z = 1, the plain cells after z = 0.
    n, door = corridor()
    m = loop_model()
    flat = predict(np.full(n, 1.0 / n), m["p_stay"], m["p_two"], ring=True)
    for z, kind in ((1, door), (0, ~door)):
        bel, _ = update(flat, likelihood(z, door, m["hit"], m["f_start"]))
        assert tied_cells(bel) == [int(c) for c in np.flatnonzero(kind)]
        assert most_likely_text(bel).startswith(f"The {int(kind.sum())} {'door' if z == 1 else 'plain'} cells tie")


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). The random beliefs below are seeded, and the inequality holds for every belief:
    # no false failure.
    post, _ = update([0.5, 0.5], [0.9, 0.1])
    assert abs(post[0] - 0.9) < 1e-12
    bel = np.zeros(20)
    bel[3], bel[4] = 0.6, 0.4
    assert abs(predict(bel, 0.5, 0.0)[4] - 0.5) < 1e-12
    # Two moves with Var[S] = 0.5 each (p_0 = p_2 = 0.25): variance 1, by the formula and by the histogram.
    assert abs(step_moments(0.25, 0.25)[1] - 0.5) < 1e-12 and abs(free_moments(3, 2, 0.25, 0.25)[1] - 1.0) < 1e-12
    assert abs(belief_moments(predict_k_times(3, 2, 0.25, 0.25)[-1])[1] - 1.0) < 1e-12
    assert predict_k_times(3, 4, 0.0, 0.0)[-1][7] == 1.0  # no slip: one spike in cell 7
    assert belief_moments(predict_k_times(15, 6, 0.15, 0.35)[-1])[1] < free_moments(15, 6, 0.15, 0.35)[1]
    n, door = corridor()
    prior = two_hypotheses_prior(n)
    assert np.allclose(update(prior, likelihood(1, door, 0.3, 0.3))[0], prior, rtol=0.0, atol=1e-15)
    lik = likelihood(0, door, 0.8, 0.1)
    assert abs(lik[door][0] / lik[~door][0] - 2.0 / 9.0) < 1e-12
    m = loop_model()
    flat = predict(np.full(n, 1.0 / n), m["p_stay"], m["p_two"], ring=True)
    first, _ = update(flat, likelihood(1, door, m["hit"], m["f_start"]))
    assert tied_cells(first) == [int(c) for c in np.flatnonzero(door)]
    rng = np.random.default_rng(4)
    for _ in range(100):
        b = rng.dirichlet(np.full(n, 0.3))
        assert effective_cells(predict(b, m["p_stay"], m["p_two"], ring=True)) >= effective_cells(b) * (1.0 - 1e-12)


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
    | Your scaffold of the prediction step: `transition_matrix`, `predict`, `run_discrete_filter` | [`mobile_robotics/sheet06_discrete_pf/exercise.py`](../../mobile_robotics/sheet06_discrete_pf/exercise.py) |
    | Our solution of the same functions | [`mobile_robotics/sheet06_discrete_pf/solution.py`](../../mobile_robotics/sheet06_discrete_pf/solution.py) |
    | Tests, with a check against simulated robots | [`mobile_robotics/sheet06_discrete_pf/tests/test_sheet06.py`](../../mobile_robotics/sheet06_discrete_pf/tests/test_sheet06.py) |
    | Your scaffold of the update step: `bayes_rule`, Freiburg sheet 03 | [`mobile_robotics/sheet03_bayes/exercise.py`](../../mobile_robotics/sheet03_bayes/exercise.py) |
    | Our solution of `bayes_rule` | [`mobile_robotics/sheet03_bayes/solution.py`](../../mobile_robotics/sheet03_bayes/solution.py) |
    | Predict and update in a hallway with doors, PoRA chapter 11 | [`third_party/pora-exercises/ch11/discrete_bayes.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch11/discrete_bayes.ipynb) |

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
    ## 1. The prediction step: a move shifts and blurs the belief

    The robot moves, but its wheels slip. Where can it be after the move?
    It gets the move $u$: one cell forward.
    The robot stays with probability $p_0$, moves one cell with $p_1 = 1 - p_0 - p_2$, or two cells with $p_2$.
    The law of total probability (T1) sums over the cell $x'$ before the move.
    The model is Markov (T3), so each term needs only $x'$ and $u$.
    So the predicted belief of cell $x$ collects the belief of every cell $x'$ that can reach $x$:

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
        "p0": _p0, "p1": 1.0 - _p0 - _p2, "p2": _p2, "mean": _mean, "var": _var, "step_mean": _step_mean,
        "step_var": _step_var, "free_mean": _free_mean, "free_var": _free_var, "total": float(_bel.sum()),
        "wall": float(_bel[-1]), "wall_effect": wall_effect(_x0, _k, _p0, _p2, _n),
        "moves": "1 move" if _k == 1 else f"{_k} moves",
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
    _wall = {
        "none": "No sequence of moves reaches the end wall, so the free-space formulas hold exactly.",
        "tiny": "Some move sequences reach the end wall, but so rarely that the free-space values agree to the printed digits.",
        "visible": f"The last cell holds {percent_text(_s['wall'])} of the belief: the end wall stops every move that would pass it. "
        "So the free-space formulas do not hold here.",
    }[_s["wall_effect"]]
    mo.vstack(
        [
            motion,
            motion_plot,
            mo.md(
                rf"""
                After {_s["moves"]} the belief has mean ${_s["mean"]:.2f}$ and variance ${_s["var"]:.4f}$ cells².
                One move has $p_1 = {_s["p1"]:.2f}$. Its length $S$ has mean $E[S] = {_s["step_mean"]:.2f}$ and variance $\operatorname{{Var}}[S] = {_s["step_var"]:.4f}$.
                In free space, away from the end wall, the mean is $x_0 + k\,E[S] = {_x0} + {_k} \cdot {_s["step_mean"]:.2f} = {_s["free_mean"]:.2f}$.
                The variance is $k \operatorname{{Var}}[S] = {_k} \cdot {_s["step_var"]:.4f} = {_s["free_var"]:.4f}$. {_wall}
                Blue bars: the belief after the last move. Dotted black line: its mean. Dashed gray, while you drag: the belief before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (motion_stats,)


@app.cell(hide_code=True)
def _(mo, motion_stats):
    _s = motion_stats
    _squeeze = (
        "The end wall stops some moves in the last cell. So the mean and the variance stay at or below the free-space values."
        if _s["wall_effect"] == "visible"
        else ""
    )
    mo.md(rf"""
    **Analogy.** Picture the belief as sand in a row of buckets. Each move pours every bucket forward.
    Now {_s["p1"] * 100:.0f} % of the sand lands one bucket on, {_s["p0"] * 100:.0f} % stays and {_s["p2"] * 100:.0f} % lands two buckets on.
    No sand gets lost.

    **Do.** Predict first, then drag to check:

    1. Drag the number of moves from its smallest to its largest value. Does the peak grow or shrink?
    2. Drag the start cell towards the end wall. Where does the belief pile up?
    3. Set $p_0$ and $p_2$ to zero. What shape does the belief have after the moves?

    **Observe.** The belief sums to ${_s["total"]:.3f}$: a move never creates or destroys belief.
    In free space each move adds ${_s["step_var"]:.4f}$ cells² of variance, so the variance after {_s["moves"]} is ${_s["free_var"]:.4f}$.
    The histogram shows ${_s["var"]:.4f}$. {_squeeze}
    Without slip, $\operatorname{{Var}}[S]$ is zero and the belief stays one spike.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_predict = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_predict])
    return (check_predict,)


@app.cell(hide_code=True)
def _(check_predict, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_predict.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _n, _door = corridor()
    _doors = number_list(np.flatnonzero(_door))
    mo.md(rf"""
    ## 2. The update step: a reading reweights the belief

    Each move blurs the belief (section 1). Only a reading can sharpen it again. How should a reading change it?
    The robot reads its door sensor. The likelihood $p(z \mid x)$ says how well cell $x$ explains the reading $z$.
    In this model the reading depends only on the current cell (T3).
    Bayes rule (T2) multiplies the predicted belief of each cell by its likelihood. Then $\eta$ rescales the sum to one:

    $$bel(x) = \eta\, p(z \mid x)\, \overline{{bel}}(x), \qquad \eta = \frac{{1}}{{\sum_x p(z \mid x)\, \overline{{bel}}(x)}}$$

    The doors fill the cells {_doors}. A door cell reads $z = 1$ with the hit rate $h$.
    A plain cell, a cell without a door, reads $z = 1$ with the false-alarm rate $f$.
    The prior below holds two hypotheses. Half the belief sits in the left half of the corridor, half in the right half.
    A Kalman filter keeps one Gaussian, a curve with one peak, so it cannot hold this prior
    ([`interactive_math/robotics/06_kalman_1d.py`](06_kalman_1d.py)).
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
                r"p(z{=}1 \mid \text{door}) &= \note{hh}{\tangle{h}},\quad p(z{=}1 \mid \text{plain}) = \note{ff}{\tangle{f}}"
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
                "ff": "false alarm: a plain cell reads door",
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
        "eta": _eta, "pz": 1.0 / _eta, "p_door": float(_lik[_door][0]), "p_plain": float(_lik[~_door][0]),
        "left_prior": float(_prior[: _n // 2].sum()), "left_post": float(_post[: _n // 2].sum()),
    }
    sensor_stats["ratio"] = sensor_stats["p_door"] / sensor_stats["p_plain"]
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
            color: { legend: true, domain: ["prior", "updated belief"], range: ["#9cbce9", "#246bce"] },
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
                Left: the likelihood of each cell (teal). Right: the prior (light blue, wide bars) and the updated belief (blue, narrow bars).
                The shaded cells are doors. Dashed gray, while you drag: the updated belief before the drag.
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
    The detective multiplies the trust in each suspect by how well the clue fits.
    Then the detective rescales the trust to the same total.

    **Do.** Predict first, then drag to check:

    1. Drag $z$ to $0$. Which half of the corridor gains belief?
    2. Make $f$ equal to $h$. What does the update do now?
    3. Set $z$ to $1$ and drag $f$ to its smallest value. What happens to the plain cells?

    **Observe.** A door cell explains the reading with ${_s["p_door"]:.2f}$, a plain cell with ${_s["p_plain"]:.2f}$.
    So the update multiplies the odds door : plain by ${_s["ratio"]:.2f}$. At a ratio of $1$ the update returns the prior.
    The normalizer $\eta = {_s["eta"]:.3f}$ is large when the reading was unlikely.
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
    _n, _ = corridor()
    _m = loop_model()
    mo.md(rf"""
    ## 3. Predict, then update, in a loop: the robot finds its cell

    A move blurs the belief (section 1), and a reading sharpens it (section 2). Which one wins over many steps?
    Now the robot starts without any idea: $bel_0(x) = 1/N$ in all $N = {_n}$ cells.
    At each step it moves one cell forward and reads the door sensor. The filter predicts, then updates:

    $$bel_t(x) = \eta_t\, p(z_t \mid x) \sum_{{x'}} p(x \mid u, x')\, bel_{{t-1}}(x')$$

    Here the corridor closes into a ring: the last cell leads to the first one.
    So no end wall piles up belief, and only the readings can locate the robot.
    The moves slip with $p_0 = {_m["p_stay"]:.2f}$ and $p_2 = {_m["p_two"]:.2f}$. The hit rate is $h = {_m["hit"]:.2f}$.
    A simulated robot obeys the same models. Its random numbers stay fixed, so a drag changes only what it must.
    The effective number of cells, $1/\sum_x bel(x)^2$, counts the cells that the belief covers.
    It is $N$ for the flat start and $1$ for a sure belief.
    For normalized weights, this is the effective sample size of Kish, *Survey Sampling* (1965).
    [`interactive_math/robotics/08_particle_filter.py`](08_particle_filter.py) uses it for particles, as deck `15-slam-gridrbpf` does on page 34.
    Sources: Thrun, Burgard and Fox (2005), Table 2.1; deck `05-prob-intro`, page 35.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    _m = loop_model()
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\text{true start: cell } \note{ss}{\tangle{s}},\qquad bel_0(x) = 1/N \\"
                r"bel_t(x) = \eta_t\, p(z_t \mid x) \sum_{x'} p(x \mid u, x')\, bel_{t-1}(x') \\"
                r"t = 1, \dots, \note{tt}{\tangle{T}},\qquad p(z{=}1 \mid \text{plain}) = \note{ff}{\tangle{f}}"
                r"\end{gathered}"
            ),
            parameters={
                "s": {"value": 1, "min_value": 0, "max_value": 19, "step": 1, "digits": 0, "color": STATE},
                "T": {"value": 10, "min_value": 1, "max_value": _m["t_max"], "step": 1, "digits": 0, "color": MODEL},
                "f": {"value": _m["f_start"], "min_value": 0.05, "max_value": 0.5, "step": 0.05, "digits": 2,
                      "color": UNCERTAINTY},
            },
            notes={
                "ss": "where the robot really starts",
                "tt": "number of move-and-read steps",
                "ff": "false alarm: a plain cell reads door",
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
    _T = int(_v["T"])
    # One run of all t_max steps. Its first T steps are the run of T steps, because the random numbers stay fixed.
    _cells_all, _z_all, _beliefs_all = loop_run(_v["s"], _m["t_max"], _v["f"])
    _cells, _z, _beliefs = _cells_all[: _T + 1], _z_all[:_T], _beliefs_all[: _T + 1]
    _beliefs0 = loop_run(_v0["s"], _v0["T"], _v0["f"])[2]
    _ref_cells, _, _ref_beliefs = loop_run(_v["s"], _m["t_max"], _m["f_start"])
    _labels = ["doors", "start"] + [f"t={t}  z={int(z)}" for t, z in enumerate(_z, start=1)]
    loop_stats = {
        "T": _T, "f": _v["f"], "true_cell": int(_cells[-1]), "near": near_truth(_beliefs[-1], int(_cells[-1])),
        "most_likely": most_likely_text(_beliefs[-1]), "events": events_text(loop_events(_cells, _z, _beliefs)),
        "eff": effective_cells(_beliefs[-1]), "eff_start": effective_cells(_beliefs[0]),
        "found": first_step_near(_beliefs_all, _cells_all, _m["found_share"]),
        "found_ref": first_step_near(_ref_beliefs, _ref_cells, _m["found_share"]),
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
                Plot.cell(plain, { x: "cell", y: "row", fill: "#e6e6e6", inset: 0.5 }),
                Plot.dot(truth, { x: "cell", y: "row", r: 4.5, fill: "white", stroke: "#222222", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={
            "grid": [{"cell": i, "row": _labels[t + 1], "p": float(p)} for t, bel in enumerate(_beliefs) for i, p in enumerate(bel)],
            "doors": [{"cell": int(c), "row": "doors"} for c in np.flatnonzero(_door)],
            "plain": [{"cell": int(c), "row": "doors"} for c in np.flatnonzero(~_door)],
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
            "tmax": _m["t_max"],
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
                Right: the effective number of cells of the belief (orange). Dashed gray, while you drag: the same curve before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (loop_stats,)


@app.cell(hide_code=True)
def _(loop_stats, mo):
    _s, _m = loop_stats, loop_model()

    def _when(t, subject):
        return f"{subject} never happens" if t is None else f"{subject} first happens at step {t}"

    _steps = "1 step" if _s["T"] == 1 else f"{_s['T']} steps"
    _ref = "" if _s["f"] == _m["f_start"] else f"With the start value $f = {_m['f_start']:.2f}$, {_when(_s['found_ref'], 'it')}."
    mo.md(rf"""
    **Analogy.** You wake up on a train and look out of the window. A church fits several towns on the line.
    A few minutes later you pass a bridge. Only one of those towns has a bridge so soon after its church.

    **Do.** Predict first, then drag to check:

    1. Set $T$ to its smallest value. The row label shows the first reading $z_1$. Which cells hold the most belief?
    2. Raise $T$ one step at a time. At which step does one peak win? Does the orange curve ever rise?
    3. Drag $f$ to its largest value. Does the robot find its cell sooner or later?

    **Observe.** At the start the belief covers ${_s["eff_start"]:.1f}$ effective cells. After {_steps} it covers ${_s["eff"]:.1f}$.
    The filter puts {_s["near"] * 100:.0f} % of the belief within two cells of the true cell {_s["true_cell"]}.
    {_s["most_likely"]}

    {_s["events"]}
    Plain cells all explain a reading equally well.
    So between two doors no reading undoes the blur of a move, and no reading shows a slip.

    The robot has found its cell once {_m["found_share"] * 100:.0f} % of the belief lies within two cells of it.
    In a run of {_m["t_max"]} steps, {_when(_s["found"], "this")}. {_ref}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_loop])
    return (check_loop,)


@app.cell(hide_code=True)
def _(check_loop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_loop.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the prediction step": mo.md(r"""
            Why a sum? The robot does not know its cell before the move, so every cell must count.
            Write $d$ for all readings and moves before step $t$, plus the move $u_t$.
            The robot stood in some cell $x'$ before the move. The law of total probability (T1) sums over all of them:

            $$p(x_t \mid d) = \sum_{x'} p(x_t \mid x_{t-1} = x', d)\; p(x_{t-1} = x' \mid d).$$

            The Markov assumption (T3): given $x'$ and $u_t$, the older data add nothing about $x_t$.
            So the first factor is $p(x_t \mid u_t, x')$.
            A second assumption: the choice of $u_t$ tells nothing more about $x_{t-1}$ than the older data do.
            Deck `05-prob-intro` calls it an independence assumption, on page 30. So the second factor is $bel(x')$.
            Together they give the prediction formula of section 1.
            The test `test_prediction_matches_simulated_robots` compares it with simulated robots.
            The test `test_sheet06_final_belief` reproduces the value of the course solution for sheet 06.
            Sources: Thrun, Burgard and Fox (2005), Section 2.4.3; deck `05-prob-intro`, pages 30, 33 and 34.
            """),
            "Derivation: the variance grows with every move": mo.md(r"""
            Why look at the mean and the variance? Two numbers then say where the belief sits and how wide it is.
            Away from the end wall, the cell after $k$ moves is $x_k = x_0 + S_1 + \dots + S_k$.
            The move lengths $S_i$ are independent. Each one is $0$, $1$ or $2$ cells with probabilities $p_0$, $p_1$, $p_2$.
            One move has

            $$E[S] = p_1 + 2p_2, \qquad \operatorname{Var}[S] = p_1 + 4p_2 - (p_1 + 2p_2)^2.$$

            Means add. Variances of independent move lengths add too (T4):

            $$E[x_k] = x_0 + k\,E[S], \qquad \operatorname{Var}[x_k] = k \operatorname{Var}[S].$$

            Source of these sums: Wasserman, *All of Statistics* (2004), chapter 3.
            The Kalman prediction of [`interactive_math/robotics/06_kalman_1d.py`](06_kalman_1d.py) adds its motion noise in the same way.

            Near the end wall the robot ends in $\min(x_k, N-1)$.
            This clip never raises a value, so the mean stays at or below $x_0 + k\,E[S]$.
            The clip also moves no two values further apart.
            For two independent copies $Y$ and $Y'$ of a random cell, $\operatorname{Var}[Y] = \tfrac{1}{2} E[(Y - Y')^2]$.
            So the clip cannot raise the variance: it stays at or below $k \operatorname{Var}[S]$.
            The test `test_free_moments_match_all_step_sequences` adds up all sequences of move lengths, with their probabilities.
            It checks the moments from a start cell far from the end wall and from one near it.
            The test `test_end_wall_never_raises_the_mean_or_the_variance` checks both bounds for every start cell and number of moves.
            """),
            "Derivation: the update step": mo.md(r"""
            Why Bayes rule? A reading is evidence about the cell, and Bayes rule (T2) turns evidence into belief.
            Bayes rule, with the background $d$ of all data before the reading:

            $$p(x \mid z, d) = \frac{p(z \mid x, d)\; p(x \mid d)}{p(z \mid d)}.$$

            The Markov assumption (T3): the reading depends only on the current cell, so $p(z \mid x, d) = p(z \mid x)$.
            The prior $p(x \mid d)$ is the predicted belief $\overline{bel}(x)$.
            The denominator does not depend on $x$. The law of total probability gives
            $p(z \mid d) = \sum_x p(z \mid x)\, \overline{bel}(x) = 1/\eta$.
            The test `test_update_matches_rejection_sampling` draws cells and readings and keeps the draws with the observed reading.
            Sources: Thrun, Burgard and Fox (2005), Table 2.1, line 4; deck `05-prob-intro`, pages 14 and 15.
            """),
            "Derivation: the loop sums over all paths": mo.md(r"""
            Why unroll the loop? The unrolled sum shows what the filter computes: every path, weighted by its moves and readings.
            Unroll the recursion back to $bel_0$. With $x_T = x$:

            $$bel_T(x) \propto \sum_{x_0, \dots, x_{T-1}} bel_0(x_0) \prod_{t=1}^{T} p(x_t \mid u, x_{t-1})\, p(z_t \mid x_t).$$

            The sum has $N^T$ paths. The filter needs only $T$ predictions and $T$ updates.
            The normalizers multiply to the probability of all readings: $\prod_t 1/\eta_t = p(z_1, \dots, z_T)$.
            The test `test_filter_equals_the_sum_over_all_paths` checks both claims, in a corridor and in a ring.
            Source: Rabiner (1989), *Proceedings of the IEEE* 77(2). Its forward procedure computes this sum.
            Its scaling coefficients are the normalizers $\eta_t$.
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
