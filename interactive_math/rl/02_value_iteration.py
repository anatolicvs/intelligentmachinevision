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
def robot_parameters():
    """Our numbers for the recycling robot of Sutton and Barto, example 3.3. The book keeps most of them as symbols."""
    return {"alpha": 0.8, "beta": 0.4, "r_search": 2.0, "r_wait": 1.0, "r_rescue": -3.0}


@app.function
def recycling_robot():
    """The recycling robot as arrays. States: 0 high, 1 low battery. Actions: 0 search, 1 wait, 2 recharge.

    P[s, a, s'] is the transition probability and R[s, a] the expected reward. Recharge exists only in
    the low state, so allowed[0, 2] is False. A search on a low battery fails with probability
    1 - beta: a person rescues the robot (reward r_rescue) and the battery is high again.
    """
    p = robot_parameters()
    P = np.zeros((2, 3, 2))
    R = np.zeros((2, 3))
    P[0, 0] = [p["alpha"], 1.0 - p["alpha"]]
    R[0, 0] = p["r_search"]
    P[0, 1] = [1.0, 0.0]
    R[0, 1] = p["r_wait"]
    P[0, 2] = [1.0, 0.0]  # not allowed; a valid row keeps P stochastic
    P[1, 0] = [1.0 - p["beta"], p["beta"]]
    R[1, 0] = (1.0 - p["beta"]) * p["r_rescue"] + p["beta"] * p["r_search"]
    P[1, 1] = [0.0, 1.0]
    R[1, 1] = p["r_wait"]
    P[1, 2] = [1.0, 0.0]
    allowed = np.array([[True, True, False], [True, True, True]])
    return {"P": P, "R": R, "allowed": allowed, "terminal": np.zeros(2, dtype=bool)}


@app.function
def cliff_settings():
    """Defaults of the course code: grid and rewards of envs/grid_world.py, gamma and theta of scripts/run_value_iteration.py."""
    return {"nrow": 4, "ncol": 12, "step": -1.0, "fall": -100.0, "gamma": 0.9, "theta": 1e-3}


@app.function
def cliff_move(s, a, nrow, ncol):
    """The cell after move a (0 up, 1 down, 2 left, 3 right) from cell s = row * ncol + col. A wall keeps the robot in place."""
    row, col = divmod(int(s), ncol)
    d_row, d_col = [(-1, 0), (1, 0), (0, -1), (0, 1)][int(a)]
    return min(nrow - 1, max(0, row + d_row)) * ncol + min(ncol - 1, max(0, col + d_col))


@app.function
def cliff_walking(slip):
    """Cliff Walking with the rules of reinforcement_learning/envs/grid_world.py, as arrays.

    The intended move happens with probability 1 - slip, each of the three other moves with
    probability slip / 3. A step costs 1, a fall into the cliff costs 100. The cliff cells and the
    goal end an episode; here they are absorbing states with reward 0, as P[s][a] of grid_world.py.
    """
    c = cliff_settings()
    nrow, ncol = c["nrow"], c["ncol"]
    n = nrow * ncol
    start, goal = (nrow - 1) * ncol, n - 1
    cliff = np.zeros(n, dtype=bool)
    cliff[start + 1 : goal] = True
    terminal = cliff.copy()
    terminal[goal] = True
    P = np.zeros((n, 4, n))
    R = np.zeros((n, 4))
    for s in range(n):
        if terminal[s]:
            P[s, :, s] = 1.0
            continue
        for a in range(4):
            for e in range(4):
                p = 1.0 - slip if e == a else slip / 3.0
                nxt = cliff_move(s, e, nrow, ncol)
                P[s, a, nxt] += p
                R[s, a] += p * (c["fall"] if cliff[nxt] else c["step"])
    return {"P": P, "R": R, "allowed": np.ones((n, 4), dtype=bool), "terminal": terminal,
            "cliff": cliff, "start": start, "goal": goal, "nrow": nrow, "ncol": ncol}


@app.function
def q_table(mdp, V, gamma):
    """Q(s, a) = R(s, a) + gamma * sum over s' of P(s' | s, a) V(s'). Minus infinity where a is not allowed."""
    q = mdp["R"] + gamma * (mdp["P"] @ np.asarray(V, dtype=float))
    return np.where(mdp["allowed"], q, -np.inf)


@app.function
def backup(mdp, V, gamma):
    """One sweep of value iteration, the Bellman optimality operator: (T V)(s) = max over a of Q(s, a)."""
    return q_table(mdp, V, gamma).max(axis=1)


@app.function
def value_iteration(mdp, v0, gamma, n):
    """The tables V_0, ..., V_n with V_{k+1} = T V_k, as an array of shape (n + 1, number of states)."""
    tables = [np.asarray(v0, dtype=float)]
    for _ in range(n):
        tables.append(backup(mdp, tables[-1], gamma))
    return np.array(tables)


@app.function
def top_actions(q, tol=1e-12):
    """The tied best actions in each row of a Q table: True where Q(s, a) equals the row maximum up to round-off.

    Float sums of tied actions can differ in the last bits. So two values count as tied when they differ by at
    most tol * (1 + |maximum|), the test of numpy.isclose with rtol = atol = tol. Not allowed actions (-inf) never tie.
    """
    return np.isclose(q, q.max(axis=1, keepdims=True), rtol=tol, atol=tol)


@app.function
def greedy(mdp, V, gamma):
    """pi(s) = argmax over a of Q(s, a). Among the tied best actions of top_actions, the lowest action index wins."""
    return top_actions(q_table(mdp, V, gamma)).argmax(axis=1)


@app.function
def policy_model(mdp, policy):
    """(P_pi, R_pi) of a policy: one action per state, or a table of action probabilities with one row per state."""
    policy = np.asarray(policy)
    probs = policy.astype(float) if policy.ndim == 2 else np.eye(mdp["R"].shape[1])[policy]
    return np.einsum("sa,sat->st", probs, mdp["P"]), np.einsum("sa,sa->s", probs, mdp["R"])


@app.function
def policy_value(mdp, policy, gamma):
    """V^pi from the linear Bellman equation (I - gamma P_pi) V = R_pi."""
    p_pi, r_pi = policy_model(mdp, policy)
    return np.linalg.solve(np.eye(len(r_pi)) - gamma * p_pi, r_pi)


@app.function
def policy_rounds(mdp, gamma, tol=1e-10):
    """Policy iteration round by round: start with the uniform policy of ex1_mdp.py, evaluate it, act greedily, repeat.

    ex1_mdp.py evaluates with sweeps; here a linear solve gives the exact value. A state keeps its action while
    that action is still greedy, so ties cannot make the loop cycle. A state that changes takes the first of its
    tied best actions. Returns the list of (policy, V^pi), one pair per evaluation; the last policy is optimal.
    """
    n_states = mdp["R"].shape[0]
    allowed = mdp["allowed"]
    policy = allowed / allowed.sum(axis=1, keepdims=True)
    rounds, current = [], None
    for _ in range(1000):
        v = policy_value(mdp, policy, gamma)
        rounds.append((policy, v))
        q = q_table(mdp, v, gamma)
        best = top_actions(q).argmax(axis=1)
        if current is not None:
            keep = q[np.arange(n_states), current] >= q.max(axis=1) - tol
            best = np.where(keep, current, best)
            if np.array_equal(best, current):
                return rounds
        current = policy = best
    raise RuntimeError("policy iteration did not stop")


@app.function
def policy_iteration(mdp, gamma, tol=1e-10):
    """Returns (V*, an optimal policy, the value table of each evaluated policy), from policy_rounds."""
    rounds = policy_rounds(mdp, gamma, tol)
    return rounds[-1][1], rounds[-1][0], [v for _, v in rounds]


@app.function
def sup_norm(x):
    """The max norm: the largest absolute entry, max over s of |x(s)|."""
    return float(np.max(np.abs(x)))


@app.function
def sweep_evaluation(mdp, rounds, gamma, theta):
    """The evaluations of policy_rounds done with sweeps, as the policy_evaluation loop of ex1_mdp.py intends.

    For each policy in turn, repeat V <- R_pi + gamma P_pi V, warm-started from the last table, until one sweep
    changes no value by theta or more. Returns the number of sweeps of each evaluation and the table at its end.
    """
    v, counts, ends = np.zeros(mdp["R"].shape[0]), [], []
    for policy, _ in rounds:
        p_pi, r_pi = policy_model(mdp, policy)
        count, change = 0, math.inf
        while change >= theta:
            nxt = r_pi + gamma * (p_pi @ v)
            count, change, v = count + 1, sup_norm(nxt - v), nxt
        counts.append(count)
        ends.append(v)
    return counts, ends


@app.function
def sweeps_needed(e0, gamma, tol):
    """The smallest k with gamma^k e0 <= tol: k = ceil(ln(tol / e0) / ln(gamma)), and 0 when e0 <= tol."""
    if e0 <= tol:
        return 0
    return int(math.ceil(math.log(tol / e0) / math.log(gamma) - 1e-12))


@app.function
def rule_of_thumb_sweeps(e0, gamma, tol):
    """About ln(e0 / tol) / (1 - gamma) sweeps: sweeps_needed with -ln(gamma) replaced by the slightly smaller 1 - gamma."""
    return math.log(e0 / tol) / (1.0 - gamma)


@app.function
def gap_guarantee(e0, gamma, gap):
    """The first sweep k with gamma^k e0 < gap / (2 gamma), strictly.

    From this sweep on, ||V_k - V*|| < Delta / (2 gamma), so no worse action can tie or beat a best one.
    """
    tol = gap / (2.0 * gamma)
    k = sweeps_needed(e0, gamma, tol)
    return k + 1 if e0 * gamma**k >= tol else k


@app.function
def b_eigenvalues(mdp, policy):
    """The eigenvalues of B, the moves of a deterministic policy between the non-terminal states, largest |lambda| first."""
    keep = ~mdp["terminal"]
    rows = mdp["P"][np.arange(len(policy)), np.asarray(policy)]
    ev = np.linalg.eigvals(rows[np.ix_(keep, keep)])
    return ev[np.argsort(-np.abs(ev), kind="stable")]


@app.function
def error_rate(mdp, policy, gamma):
    """The long-run factor of one sweep: gamma times the spectral radius rho of B.

    Once the greedy policy is optimal, V_(k+1) - V* = gamma P_pi (V_k - V*). A terminal state keeps
    V = V* = 0, so its error stays 0. A task that ends thus loses error at each sweep, and the factor
    drops below gamma. Without terminal states P_pi is stochastic, its spectral radius is 1, and the factor is gamma.
    """
    return float(gamma * np.abs(b_eigenvalues(mdp, policy)[0]))


@app.function
def swing_eigenvalue(mdp, policy):
    """The eigenvalue of B with a negative real part and the largest |lambda| (0 if none): the mode that flips its sign each sweep."""
    ev = b_eigenvalues(mdp, policy)
    neg = ev[ev.real < 0]
    return complex(neg[0]) if neg.size else 0j


@app.function
def late_factor(errors, floor=1e-9, span=10):
    """The mean factor per sweep over the last span sweeps with an error above floor: (e_b / e_(b - span))^(1 / span).

    The errors never rise (contraction), so the sweeps above the floor are 0..b. Returns (factor, span used,
    the largest one-sweep ratio e_j / e_(j-1) of these sweeps).
    """
    errors = np.asarray(errors, dtype=float)
    above = np.nonzero(errors > floor)[0]
    b = int(above[-1]) if above.size else 0
    span = min(span, b)
    if not span:
        return 0.0, 0, 0.0
    ratios = errors[b - span + 1 : b + 1] / errors[b - span : b]
    return float((errors[b] / errors[b - span]) ** (1.0 / span)), span, float(ratios.max())


@app.function
def stop_rule_error(theta, gamma):
    """If one sweep changes no value by theta or more, the new table lies within gamma theta / (1 - gamma) of V*."""
    return gamma * theta / (1.0 - gamma)


@app.function
def greedy_loss_bound(eps, gamma):
    """Singh and Yee (1994): a policy greedy for V with ||V - V*|| <= eps loses at most 2 gamma eps / (1 - gamma)."""
    return 2.0 * gamma * eps / (1.0 - gamma)


@app.function
def action_gap(q_star, terminal, tol=1e-9):
    """Delta: over the non-terminal states, the smallest gap between the best Q* value and a worse one."""
    best = q_star.max(axis=1)
    worse = np.where(q_star < best[:, None] - tol, q_star, -np.inf).max(axis=1)
    gaps = (best - worse)[~terminal & np.isfinite(worse)]
    return float(gaps.min()) if gaps.size else math.inf


@app.function
def stop_sweep(mdp, v0, gamma, theta, cap=20000):
    """The usual stop rule for the convergence-check TODO of ex1_mdp.py, max_diff < theta.

    Returns (k, V_k) for the first k with max over s of |V_k(s) - V_{k-1}(s)| < theta.
    """
    v = np.asarray(v0, dtype=float)
    for k in range(1, cap + 1):
        nxt = backup(mdp, v, gamma)
        if sup_norm(nxt - v) < theta:
            return k, nxt
        v = nxt
    raise RuntimeError("no stop within the cap")


@app.function
def route(mdp, policy, max_steps=60):
    """The cells that the robot visits from the start when every move goes as intended. Stops at the end or a loop."""
    cells, s = [mdp["start"]], mdp["start"]
    for _ in range(max_steps):
        if mdp["terminal"][s]:
            break
        s = cliff_move(s, policy[s], mdp["nrow"], mdp["ncol"])
        if s in cells:
            break
        cells.append(s)
    return cells


@app.function
def contraction_run(gamma, v0, n, theta):
    """Value iteration on the recycling robot from v0, measured against V* of policy iteration.

    Returns the tables V_0..V_n, V*, the errors e_j = ||V_j - V*||, the bound gamma^j e_0, the largest
    one-sweep ratio e_j / e_(j-1), the sweeps that the bound needs to reach theta, the first sweep
    with e_j <= theta, and the stop of the rule max_diff < theta. The ratio counts only while e_(j-1) > 1e-6:
    the round-off of a table is about 1e-13, so it moves a counted ratio by less than 1e-6.
    """
    mdp = recycling_robot()
    v_star, policy, _ = policy_iteration(mdp, gamma)
    tables = value_iteration(mdp, v0, gamma, n)
    errors = np.abs(tables - v_star).max(axis=1)
    bounds = errors[0] * gamma ** np.arange(n + 1)
    live = errors[:-1] > 1e-6
    ratios = errors[1:][live] / errors[:-1][live]
    v, first_below = tables[0], 0
    while sup_norm(v - v_star) > theta:
        v, first_below = backup(mdp, v, gamma), first_below + 1
    stop, v_stop = stop_sweep(mdp, v0, gamma, theta)
    return {"tables": tables, "v_star": v_star, "policy": policy, "errors": errors, "bounds": bounds,
            "max_ratio": float(ratios.max()) if ratios.size else 0.0,
            "bound_sweeps": sweeps_needed(errors[0], gamma, theta), "first_below": first_below,
            "stop": stop, "stop_error": sup_norm(v_stop - v_star), "stop_bound": stop_rule_error(theta, gamma)}


@app.function
def robot_bound_sweeps(gamma, v0, theta):
    """On the recycling robot from v0: the sweeps that the bound gamma^k e_0 needs to reach theta, and e_0."""
    e0 = sup_norm(np.asarray(v0, dtype=float) - policy_iteration(recycling_robot(), gamma)[0])
    return sweeps_needed(e0, gamma, theta), e0


@app.function
def greedy_classes(top, optimal, live):
    """Classes of the cells from their tied best actions top (cells x actions, or sweeps x cells x actions).

    A cell is wrong when none of its tied best actions is optimal: the values rank a worse action first.
    It is a tie when they hold an optimal and a worse action. Terminal cells (live False) are neither.
    Returns (wrong, tie) as boolean arrays.
    """
    has_best = (top & optimal).any(axis=-1)
    has_worse = (top & ~optimal).any(axis=-1)
    return ~has_best & live, has_best & has_worse & live


@app.function
def greedy_run(slip, gamma, n, theta):
    """Value iteration on Cliff Walking from V_0 = 0, as in ex1_mdp.py, with the greedy policy after each sweep.

    An action is optimal when its Q* value lies within 1e-9 of the best one. greedy_classes marks the wrong
    and the tie cells of each sweep; worse_pick marks the cells where the greedy policy takes a worse action.
    Also returns the first sweep from which no cell is wrong or a tie (None if one is left at sweep n), the
    stop of the rule max_diff < theta with its wrong and tie counts, the errors of policy iteration after
    each evaluation and the sweeps that these evaluations need with sweeps, the action gap Delta with the
    sweep that it guarantees, the long-run error factor with rho and the swing eigenvalue of B, the mean
    factor of the last sweeps above 1e-9 with their largest one-sweep ratio, whether the optimal route from
    S stops before an end (stays), and the first sweep with an error below 1e-9 (or None).
    """
    mdp = cliff_walking(slip)
    rounds = policy_rounds(mdp, gamma)
    pi_star, v_star = rounds[-1]
    q_star = q_table(mdp, v_star, gamma)
    optimal = q_star >= q_star.max(axis=1, keepdims=True) - 1e-9
    live = ~mdp["terminal"]
    zeros = np.zeros(len(v_star))
    tables = value_iteration(mdp, zeros, gamma, n)
    errors = np.abs(tables - v_star).max(axis=1)
    tops = np.array([top_actions(q_table(mdp, v, gamma)) for v in tables])
    policies = tops.argmax(axis=2)
    wrong_cells, tie_cells = greedy_classes(tops, optimal, live)
    worse_pick = ~optimal[np.arange(len(v_star)), policies] & live
    open_cells = (wrong_cells | tie_cells).sum(axis=1)
    unsettled = np.nonzero(open_cells)[0]
    settled = None if open_cells[-1] else (int(unsettled[-1]) + 1 if unsettled.size else 0)
    stop, v_stop = stop_sweep(mdp, zeros, gamma, theta)
    stop_wrong, stop_ties = greedy_classes(top_actions(q_table(mdp, v_stop, gamma)), optimal, live)
    gap = action_gap(q_star, mdp["terminal"])
    tiny = np.nonzero(errors < 1e-9)[0]
    counts, _ = sweep_evaluation(mdp, rounds, gamma, theta)
    swing = swing_eigenvalue(mdp, pi_star)
    late, span, late_top = late_factor(errors)
    return {"mdp": mdp, "v_star": v_star, "pi_star": pi_star, "tables": tables, "errors": errors,
            "policies": policies, "wrong_cells": wrong_cells, "tie_cells": tie_cells,
            "wrong": wrong_cells.sum(axis=1), "ties": tie_cells.sum(axis=1), "worse_pick": worse_pick,
            "settled": settled, "stop": stop, "stop_wrong": int(stop_wrong.sum()), "stop_ties": int(stop_ties.sum()),
            "pi_errors": [sup_norm(v - v_star) for _, v in rounds], "pi_sweeps": int(sum(counts)),
            "gap": gap, "gap_sweeps": gap_guarantee(errors[0], gamma, gap),
            "rate": error_rate(mdp, pi_star, gamma), "rho": float(np.abs(b_eigenvalues(mdp, pi_star)[0])),
            "swing": swing, "late": late, "late_span": span, "late_top": late_top,
            "stays": bool(live[route(mdp, pi_star)[-1]]),
            "exact": int(tiny[0]) if tiny.size else None, "cells": int(np.sum(live))}


@app.function
def decade_ticks(values):
    """Ticks of a log axis at powers of ten around the positive values: (domain, ticks), at most 7 ticks."""
    v = np.asarray([x for x in values if x > 0], dtype=float)
    lo, hi = math.floor(math.log10(v.min())), math.ceil(math.log10(v.max()))
    hi = hi if hi > lo else lo + 1
    step = max(1, math.ceil((hi - lo) / 6))
    return [10.0**lo, 10.0**hi], [10.0**e for e in range(hi, lo - 1, -step)]


@app.function
def tex_num(x, digits=3):
    """A number as LaTeX for the live text: a decimal when 0.001 <= |x| < 10^5 (or 0), else m \\cdot 10^{e} with 1 <= |m| < 10."""
    x = float(x)
    if x == 0.0 or 1e-3 <= abs(x) < 1e5:
        text = f"{x:.{digits}g}"
        return text if "e" not in text else f"{x:.0f}"
    exp = math.floor(math.log10(abs(x)))
    mant = float(f"{x / 10.0**exp:.{digits}g}")
    if abs(mant) >= 10.0:  # the rounding carried over, as 9.9996 -> 10
        mant, exp = mant / 10.0, exp + 1
    return rf"{mant:.{digits}g} \cdot 10^{{{exp}}}"


@app.function
def teach_back_case():
    """The numbers of the teach-back question: discount, start error and threshold."""
    return {"gamma": 0.9, "e0": 10.0, "theta": 1e-3}


@app.function
def do_cases():
    """The settings that the Do tasks name, so the tasks, the live text and the tests share them.

    gammas: the drag of section 1, task 1. far_v0 and bend_v0: start tables of tasks 2 and 3.
    slips: the two slips of section 2, task 2. stop_case: (slip, gamma) of section 2, task 3.
    """
    return {"gammas": (0.9, 0.99), "far_v0": (60, -60), "bend_v0": (16, 60), "slips": (0.0, 0.2),
            "stop_case": (0.01, 0.5)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does it mean that the Bellman backup T is a gamma-contraction in the max norm?",
         "For any two value tables U and V: $\\max_{s}$ |TU(s) - TV(s)| <= gamma * $\\max_{s}$ |U(s) - V(s)|. "
         "One sweep multiplies the largest gap by gamma or less."),
        ("Why does value iteration reach the same optimal table from every start table?",
         "V* is the only fixed point, V* = TV*. The error obeys ||$V_{k}$ - V*|| <= $\\gamma^{k}$ ||$V_{0}$ - V*||, and $\\gamma^{k}$ goes to 0."),
        ("How many sweeps does the bound need to bring the error from e0 down to tol?",
         "k = ceil(ln(tol / e0) / ln(gamma)). For gamma near 1 this is about ln(e0 / tol) / (1 - gamma) sweeps."),
        ("Value iteration stops when one sweep changes no value by theta or more. How far from V* can the values still be?",
         "At most gamma * theta / (1 - gamma). With gamma = 0.9 and theta = 0.001 that is 0.009."),
        ("How do value iteration and policy iteration use pi(s) = $\\arg\\max_{a}$ Q(s, a)?",
         "Value iteration uses it once, after the values converge. Policy iteration uses it in every round: "
         "evaluate the policy, then act greedily. It stops when the greedy policy repeats."),
        ("Why is the greedy policy often optimal long before the values converge?",
         "The argmax needs only the order of the Q-values. Once ||V - V*|| < Delta / (2 gamma), "
         "with Delta the smallest action gap, no worse action can win or tie."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Chances: nonnegative, sum to one",
         r"The chances $P(s' \mid s, a)$ of one state and one action are zero or more, and they add up to one."),
        ("T2", "The max beats each entry",
         "The maximum of a list is at least as large as each of its entries."),
        ("T3", "V star is a fixed point",
         r"The optimal table is a fixed point of one sweep: $V^* = TV^*$."),
        ("T4", "Argmax sees only the order",
         "The argmax of a list depends only on the order of its entries, not on their sizes."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "One sweep shrinks gaps by gamma", ["T1", "T2"]),
        ("E", "Error falls at least geometrically", ["C", "T3"]),
        ("G", "Greedy is right before values settle", ["E", "T4"]),
        ("P", "Both methods reach the optimal policy", ["E", "G"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Each step multiplies an error by 0.5 or less. The error starts at 8. How large can it be after 3 steps?",
         "1", ["4", "6.5"],
         r"Three halvings: $8 \cdot 0.5^3 = 1$. The answer 6.5 subtracts 0.5 per step instead of multiplying. "
         "The answer 4 halves only once. "
         "If this was new, read [Contraction mappings](../math_for_robotics/09_contraction_mapping.py), section 1."),
        ("footing", "A cell pays -1 now. Its best move lands on a cell worth 10 for sure. With γ = 0.9, what is the cell worth?",
         "8", ["9", "8.1"],
         r"The Bellman equation gives $-1 + 0.9 \cdot 10 = 8$. The answer 9 forgets the reward now. "
         "The answer 8.1 discounts the reward now as well. "
         "If this was new, read [Markov decision processes](01_mdp_bellman.py), section 1."),
        ("footing", "Two value tables differ by 3, -5 and 1 in their three states. What is their max-norm distance?",
         "5", ["3", "9"],
         "The max norm takes the largest absolute entry: |-5| = 5. The answer 3 forgets the absolute value. "
         "The answer 9 adds all gaps. "
         "If this was new, read [Contraction mappings](../math_for_robotics/09_contraction_mapping.py), section 1."),
        (1, "γ = 0.9, and $V_{0}$ starts 10 away from V*. After 10 sweeps, how large can the error still be?",
         "About 3.5", ["About 9", "About 0"],
         r"The bound is $\gamma^k e_0 = 0.9^{10} \cdot 10 = 3.49$. The answer 9 shrinks only once. "
         "The answer 0 subtracts 10 % of the start error per sweep. "
         "A contraction multiplies, so its bound never reaches 0 after finitely many sweeps."),
        (1, "Can one sweep raise the error of one single state?",
         "Yes, while the largest error still falls",
         ["No, the error of every state falls", "Yes, and the largest error rises too"],
         r"The contraction (T1, T2) bounds only the largest gap, the max norm. Try $V_0 = (16, 60)$ at $\gamma = 0.9$. "
         "The error of the high state rises from 0.95 to 7.37. The largest error falls from 44.7 to 39.7. "
         "The trap reads the bound as a rule for each state."),
        (2, "$V_{k}$ still has an error. When is every greedy action optimal for sure?",
         "Once the error is below Δ/(2γ)", ["Only once the error is exactly 0", "Once the error is below Δ"],
         r"Each Q-value can move by $\gamma e_k$. A worse action needs $\Delta \le 2\gamma e_k$ to tie with the best one. "
         "The answer Δ forgets that the best value can move down as well. "
         r"The greedy rule needs only the order (T4). At slip 0.1 and $\gamma = 0.9$ it settles at sweep 14, "
         "while the error is still 0.97."),
        (2, "Slip 0.01 and γ = 0.5. The stop rule fires once no value changes by 0.001. Is the greedy policy optimal there?",
         "No, some cells still rank a worse action first",
         ["Yes, a tiny last change means optimal actions", "Yes, the stop rule waits for the exact V*"],
         "The stop rule fires at sweep 11, and 4 cells are still wrong there. The policy settles only at sweep 14. "
         r"A small last change bounds the error by $\gamma\theta/(1-\gamma)$. That bound does not see the action gap."),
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
def random_mdp(seed, n_states=4, n_actions=3):
    """A random finite task for the tests: Dirichlet rows for P, normal rewards. Seeded."""
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(n_states), size=(n_states, n_actions))
    R = rng.normal(0.0, 1.0, size=(n_states, n_actions))
    return {"P": P, "R": R, "allowed": np.ones((n_states, n_actions), dtype=bool),
            "terminal": np.zeros(n_states, dtype=bool)}


@app.function
def brute_force_optimum(mdp, gamma):
    """V* as the best value per state over all deterministic policies, each evaluated by a linear solve."""
    choices = [np.nonzero(row)[0] for row in mdp["allowed"]]
    grid = np.stack(np.meshgrid(*choices, indexing="ij"), axis=-1).reshape(-1, len(choices))
    return np.max([policy_value(mdp, pi, gamma) for pi in grid], axis=0)


@app.function
def test_robot_matches_the_book_table():
    # The transition table of Sutton and Barto, example 3.3, written row by row: (s, a, s', p, r).
    p = robot_parameters()
    a, b, rs, rw = p["alpha"], p["beta"], p["r_search"], p["r_wait"]
    rows = [(0, 0, 0, a, rs), (0, 0, 1, 1 - a, rs), (1, 0, 0, 1 - b, p["r_rescue"]), (1, 0, 1, b, rs),
            (0, 1, 0, 1.0, rw), (1, 1, 1, 1.0, rw), (1, 2, 0, 1.0, 0.0)]
    mdp = recycling_robot()
    for s, act in [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]:
        mine = [(s2, pr, r) for (s1, a1, s2, pr, r) in rows if (s1, a1) == (s, act)]
        assert abs(sum(pr for _, pr, _ in mine) - 1.0) < 1e-12
        assert abs(mdp["R"][s, act] - sum(pr * r for _, pr, r in mine)) < 1e-12
        for s2, pr, _ in mine:
            assert abs(mdp["P"][s, act, s2] - pr) < 1e-12
    assert not mdp["allowed"][0, 2] and mdp["allowed"][1].all()


@app.function
def test_backup_is_a_gamma_contraction():
    # A theorem, so a correct backup never fails; the seed only picks the examples.
    rng = np.random.default_rng(0)
    cases = [(random_mdp(1), 0.9), (random_mdp(2, 6, 2), 0.5), (recycling_robot(), 0.95), (cliff_walking(0.2), 0.99)]
    for mdp, gamma in cases:
        n = mdp["R"].shape[0]
        for _ in range(200):
            u, v = rng.normal(0.0, 10.0, n), rng.normal(0.0, 10.0, n)
            assert sup_norm(backup(mdp, u, gamma) - backup(mdp, v, gamma)) <= gamma * sup_norm(u - v) + 1e-12
        # The factor gamma is sharp: a shift by a constant c moves every backed-up value by gamma c.
        assert abs(sup_norm(backup(mdp, u + 5.0, gamma) - backup(mdp, u, gamma)) - 5.0 * gamma) < 1e-9


@app.function
def test_policy_iteration_matches_brute_force():
    for mdp, gamma in [(recycling_robot(), 0.5), (recycling_robot(), 0.9), (random_mdp(3, 3, 3), 0.8),
                       (random_mdp(4, 4, 2), 0.95)]:
        # rtol=0: the tolerance is the absolute atol, not atol plus the default 1e-5 * |V|.
        best = brute_force_optimum(mdp, gamma)
        v_star, policy, _ = policy_iteration(mdp, gamma)
        assert np.allclose(v_star, best, rtol=0, atol=1e-10)
        assert np.allclose(policy_value(mdp, policy, gamma), best, rtol=0, atol=1e-10)
        sweeps = sweeps_needed(sup_norm(best), gamma, 1e-10)
        assert np.allclose(value_iteration(mdp, np.zeros(len(best)), gamma, sweeps)[-1], best, rtol=0, atol=1e-9)


@app.function
def test_errors_stay_below_the_bound():
    # V* comes from brute force here, not from the policy iteration inside contraction_run.
    mdp = recycling_robot()
    for gamma in (0.5, 0.9, 0.99):
        best = brute_force_optimum(mdp, gamma)
        for v0 in [(0.0, 0.0), (60.0, -60.0), (-60.0, 60.0), (5.0, 3.0)]:
            run = contraction_run(gamma, v0, 40, 1e-3)
            assert np.allclose(run["v_star"], best, rtol=0, atol=1e-10)
            errors = np.abs(run["tables"] - best).max(axis=1)
            assert np.all(errors <= errors[0] * gamma ** np.arange(41) * (1 + 1e-9) + 1e-12)
            assert run["max_ratio"] <= gamma + 1e-6
            assert run["first_below"] <= run["bound_sweeps"]
            far = value_iteration(mdp, v0, gamma, run["first_below"])
            assert sup_norm(far[-1] - best) <= 1e-3 < (sup_norm(far[-2] - best) if len(far) > 1 else 1.0)
    # Task 3 of section 1: from bend_v0 one sweep raises the error of the high state, while the largest error falls.
    run = contraction_run(do_cases()["gammas"][0], do_cases()["bend_v0"], 1, 1e-3)
    per_state = np.abs(run["tables"] - run["v_star"])
    assert per_state[1, 0] > per_state[0, 0] and run["errors"][1] < run["errors"][0]


@app.function
def test_cliff_start_value_is_a_geometric_sum():
    # Without slip the best route has 13 steps of reward -1: up, 11 cells along the edge, down into the goal.
    c = cliff_settings()
    gamma = c["gamma"]
    mdp = cliff_walking(0.0)
    v_star, policy, _ = policy_iteration(mdp, gamma)
    steps = 1 + (c["ncol"] - 1) + 1
    assert abs(v_star[mdp["start"]] + (1.0 - gamma**steps) / (1.0 - gamma)) < 1e-10
    assert len(route(mdp, policy)) == steps + 1
    assert abs(v_star[mdp["goal"] - c["ncol"]] + 1.0) < 1e-12  # the cell above the goal: one step


@app.function
def test_policy_value_matches_monte_carlo():
    # 20,000 simulated episodes estimate V^pi(start) with a standard error of about 0.12 (return std about 17).
    # The 0.6 tolerance is 5 standard errors: a correct solver fails with probability below 1e-6.
    # The simulator uses only the grid rules, not the arrays P and R of cliff_walking().
    c = cliff_settings()
    slip, gamma, nrow, ncol = 0.1, c["gamma"], c["nrow"], c["ncol"]
    mdp = cliff_walking(slip)
    _, policy, _ = policy_iteration(mdp, gamma)
    rng = np.random.default_rng(7)
    n = 20_000
    s = np.full(n, mdp["start"])
    alive = np.ones(n, dtype=bool)
    ret = np.zeros(n)
    discount = 1.0
    for _ in range(300):
        a = policy[s]
        move = np.where(rng.random(n) < slip, (a + rng.integers(1, 4, n)) % 4, a)
        row = np.clip(s // ncol + np.array([-1, 1, 0, 0])[move], 0, nrow - 1)
        col = np.clip(s % ncol + np.array([0, 0, -1, 1])[move], 0, ncol - 1)
        fell = (row == nrow - 1) & (col >= 1) & (col <= ncol - 2)
        ret += np.where(alive, discount * np.where(fell, c["fall"], c["step"]), 0.0)
        s = np.where(alive, row * ncol + col, s)
        alive &= ~(fell | ((row == nrow - 1) & (col == ncol - 1)))
        discount *= gamma
    exact = policy_value(mdp, policy, gamma)[mdp["start"]]
    assert abs(float(ret.mean()) - exact) < 0.6


@app.function
def test_stop_rule_bound():
    # ||V_(k+1) - V*|| <= gamma / (1 - gamma) * ||V_(k+1) - V_k|| along every run.
    for mdp, gamma in [(recycling_robot(), 0.9), (random_mdp(5), 0.97), (cliff_walking(0.2), 0.9)]:
        v_star = brute_force_optimum(mdp, gamma) if mdp["R"].shape[0] < 10 else policy_iteration(mdp, gamma)[0]
        tables = value_iteration(mdp, np.zeros(len(v_star)), gamma, 300)
        err = np.abs(tables[1:] - v_star).max(axis=1)
        step = np.abs(np.diff(tables, axis=0)).max(axis=1)
        assert np.all(err <= gamma / (1.0 - gamma) * step + 1e-9)
        k, v = stop_sweep(mdp, np.zeros(len(v_star)), gamma, 1e-3)
        assert sup_norm(v - v_star) <= stop_rule_error(1e-3, gamma) + 1e-12
    assert abs(stop_rule_error(0.001, 0.9) - 0.009) < 1e-15  # the number on the recall card
    # Evaluation by sweeps is the same contraction for a fixed policy: each evaluation of sweep_evaluation
    # ends within gamma theta / (1 - gamma) of V^pi, which a linear solve gives exactly.
    for slip, gamma in [(0.1, 0.9), (0.0, 0.99), (0.3, 0.6)]:
        mdp = cliff_walking(slip)
        rounds = policy_rounds(mdp, gamma)
        counts, ends = sweep_evaluation(mdp, rounds, gamma, 1e-3)
        assert len(counts) == len(rounds) and min(counts) >= 1
        start = np.zeros(len(ends[0]))
        for (policy, v_pi), count, v in zip(rounds, counts, ends):
            assert sup_norm(v - v_pi) <= stop_rule_error(1e-3, gamma) + 1e-12
            # The count is the first sweep that changes no value by theta: replay the sweeps from the last table.
            p_pi, r_pi = policy_model(mdp, policy)
            tables = [start]
            for _ in range(count):
                tables.append(r_pi + gamma * (p_pi @ tables[-1]))
            changes = [sup_norm(b - a) for a, b in zip(tables[:-1], tables[1:])]
            assert changes[-1] < 1e-3 <= min(changes[:-1] + [math.inf]) and sup_norm(tables[-1] - v) < 1e-12
            start = v


@app.function
def test_greedy_policy_is_optimal_inside_the_gap():
    # If ||V - V*|| < Delta / (2 gamma), the greedy policy of V is optimal: its own value (a linear solve) is V*.
    # A theorem, so a correct helper never fails; the seed only picks the examples.
    rng = np.random.default_rng(11)
    for slip, gamma in [(0.1, 0.9), (0.2, 0.99), (0.0, 0.9)]:
        mdp = cliff_walking(slip)
        v_star, _, _ = policy_iteration(mdp, gamma)
        q_star = q_table(mdp, v_star, gamma)
        optimal = q_star >= q_star.max(axis=1, keepdims=True) - 1e-9
        gap = action_gap(q_star, mdp["terminal"])
        loop = min(q_star[s].max() - q for s in range(len(v_star)) if not mdp["terminal"][s]
                   for q in q_star[s] if q < q_star[s].max() - 1e-9)
        assert abs(gap - loop) < 1e-12
        for _ in range(30):
            noise = rng.uniform(-1.0, 1.0, len(v_star))
            noise *= 0.99 * gap / (2.0 * gamma) / sup_norm(noise)
            pi = greedy(mdp, v_star + noise, gamma)
            assert np.allclose(policy_value(mdp, pi, gamma), v_star, rtol=0, atol=1e-8)
            # No worse action even ties for the top value, so any tie rule gives an optimal policy.
            assert not (top_actions(q_table(mdp, v_star + noise, gamma)) & ~optimal).any()


@app.function
def test_gap_guarantee_holds_in_real_runs():
    # A theorem, so a correct helper never fails. The loop recomputes the sweep without the closed form.
    for slip, gamma in [(0.0, 0.5), (0.3, 0.5), (0.0, 0.9), (0.1, 0.9), (0.3, 0.9)]:
        run = greedy_run(slip, gamma, 80, 1e-3)
        e0, tol, k = run["errors"][0], run["gap"] / (2.0 * gamma), 0
        while e0 * gamma**k >= tol:
            k += 1
        assert run["gap_sweeps"] == k <= 80
        assert not run["wrong"][k:].any() and not run["ties"][k:].any()


@app.function
def test_error_rate_matches_power_iteration_through_the_backup():
    # Power iteration through the real backup: push a small error d through T, rescale, repeat.
    # Near V* the greedy policy stays optimal, so d -> gamma P_pi d, and the factor tends to gamma rho.
    # Deterministic: |lambda_2 / lambda_1| < 0.97 here, so 400 rounds leave a residue below 1e-5.
    for slip, gamma in [(0.1, 0.9), (0.3, 0.9), (0.2, 0.99)]:
        mdp = cliff_walking(slip)
        v_star, pi, _ = policy_iteration(mdp, gamma)
        d = np.where(mdp["terminal"], 0.0, 1e-4)
        for _ in range(400):
            nxt = backup(mdp, v_star + d, gamma) - v_star
            factor = sup_norm(nxt) / sup_norm(d)
            d = nxt / sup_norm(nxt) * 1e-4
        assert abs(factor - error_rate(mdp, pi, gamma)) < 1e-5 < gamma - factor
    # The robot never stops: the factor is gamma itself, and the late error ratio of a real run shows it.
    mdp = recycling_robot()
    for gamma in (0.9, 0.99):
        assert abs(error_rate(mdp, policy_iteration(mdp, gamma)[1], gamma) - gamma) < 1e-12
        errors = contraction_run(gamma, (0.0, 0.0), 40, 1e-3)["errors"]
        assert abs(errors[40] / errors[39] - gamma) < 1e-9
    # late_factor returns the ratio of a geometric sequence exactly, and stops at the floor.
    factor, span, top = late_factor(3.0 * 0.7 ** np.arange(80))
    assert abs(factor - 0.7) < 1e-12 and abs(top - 0.7) < 1e-12 and span == 10
    # Task 3 of section 2. The last 10 sweeps above the floor still include early sweeps with a ratio near gamma,
    # so their mean factor lies far above gamma rho. The caption names these early sweeps as the cause.
    slip, gamma = do_cases()["stop_case"]
    run = greedy_run(slip, gamma, 60, 1e-3)
    e = run["errors"]
    b = int(np.nonzero(e > 1e-9)[0][-1])
    ratios = e[1 : b + 1] / e[:b]  # ratios[j - 1] = e_j / e_(j-1)
    assert run["late"] > 2.0 * run["rate"] and abs(run["late_top"] - ratios[b - 10 :].max()) < 1e-12
    assert run["late_top"] > 0.9 * gamma and run["late_span"] == 10
    # B also has a real eigenvalue close to -rho. Its mode flips sign each sweep, so the last five single ratios
    # go up and down in turn. A mean over two sweeps cancels most of this swing: these means fall steadily.
    assert abs(run["swing"].imag) < 1e-12 and -run["swing"].real > 0.95 * run["rho"]
    last = ratios[-5:]
    steps = np.sign(np.diff(last))
    assert np.all(steps[1:] == -steps[:-1]) and last.max() > 2.0 * last.min()
    assert np.all(np.diff(np.sqrt(last[1:] * last[:-1])) < 0)


@app.function
def test_greedy_loss_stays_below_singh_yee():
    # A theorem, so a correct greedy() and policy_value() never fail; the seed only picks the examples.
    rng = np.random.default_rng(12)
    for mdp, gamma in [(cliff_walking(0.1), 0.9), (random_mdp(6, 5, 3), 0.95), (recycling_robot(), 0.9)]:
        v_star, _, _ = policy_iteration(mdp, gamma)
        for scale in (0.1, 1.0, 10.0):
            for _ in range(20):
                v = v_star + rng.uniform(-scale, scale, len(v_star))
                loss = sup_norm(v_star - policy_value(mdp, greedy(mdp, v, gamma), gamma))
                assert loss <= greedy_loss_bound(sup_norm(v - v_star), gamma) + 1e-9
    # The bound is tight, so the test also pins its constant 2 gamma / (1 - gamma). State 0: action 0 goes to
    # state 1 (reward 0), action 1 stays (reward d). State 1 stays (reward 1), so V*(1) = 1 / (1 - gamma).
    # V = V* + (eps, -eps) makes the greedy policy stay in state 0, and the loss is 2 gamma eps / (1 - gamma) - d / (1 - gamma).
    gamma, eps, d = 0.9, 0.5, 1e-6
    P = np.zeros((2, 2, 2))
    P[0, 0, 1] = P[0, 1, 0] = P[1, :, 1] = 1.0
    mdp = {"P": P, "R": np.array([[0.0, d], [1.0, 1.0]]), "allowed": np.ones((2, 2), dtype=bool),
           "terminal": np.zeros(2, dtype=bool)}
    v_star = brute_force_optimum(mdp, gamma)
    pi = greedy(mdp, v_star + np.array([eps, -eps]), gamma)
    loss = sup_norm(v_star - policy_value(mdp, pi, gamma))
    assert pi[0] == 1 and abs(loss - (greedy_loss_bound(eps, gamma) - d / (1.0 - gamma))) < 1e-9


@app.function
def test_wrong_actions_are_exactly_the_costly_ones():
    # The greedy policy loses value exactly when it takes a worse action somewhere: in every wrong cell, or in a
    # tie that the first-action rule breaks toward a worse action. With no wrong cell and no tie it has value V*.
    c = cliff_settings()
    for slip in (0.0, 0.1, 0.3):
        run = greedy_run(slip, c["gamma"], 40, c["theta"])
        for k in range(41):
            loss = sup_norm(run["v_star"] - policy_value(run["mdp"], run["policies"][k], c["gamma"]))
            assert (loss > 1e-9) == bool(run["worse_pick"][k].any())
            assert not (run["wrong_cells"][k] & ~run["worse_pick"][k]).any()
            assert not (run["worse_pick"][k] & ~run["wrong_cells"][k] & ~run["tie_cells"][k]).any()
    # Without slip the values never rank a worse action first: all marked cells are ties.
    for gamma in (0.5, 0.9, 0.99):
        assert not greedy_run(0.0, gamma, 60, c["theta"])["wrong"].any()
    # The case of task 3 in section 2: the stop rule fires while some cell is still wrong, and the policy loses value.
    slip, gamma = do_cases()["stop_case"]
    run = greedy_run(slip, gamma, 60, c["theta"])
    k, v = stop_sweep(run["mdp"], np.zeros(len(run["v_star"])), gamma, c["theta"])
    loss = sup_norm(run["v_star"] - policy_value(run["mdp"], greedy(run["mdp"], v, gamma), gamma))
    assert run["stop"] == k < run["settled"] and run["stop_wrong"] > 0 and loss > 1e-6


@app.function
def test_ties_match_exact_arithmetic():
    # Exact fractions decide the ties without round-off. The float run with top_actions must give the same wrong
    # and tie cells and the same first tied action. At slip 0.01, gamma 0.52 and sweep 2, the four Q-values of the
    # top left cell tie exactly, but their float sums differ in the last bit, so a plain argmax picks "down".
    from fractions import Fraction

    c = cliff_settings()
    nrow, ncol = c["nrow"], c["ncol"]
    n = nrow * ncol
    cliff = set(range((nrow - 1) * ncol + 1, n - 1))
    ends = cliff | {n - 1}
    for slip, gamma in [(Fraction(1, 100), Fraction(13, 25)), (Fraction(1, 10), Fraction(9, 10))]:
        run = greedy_run(float(slip), float(gamma), 4, c["theta"])
        q_star = q_table(run["mdp"], run["v_star"], float(gamma))
        optimal = q_star >= q_star.max(axis=1, keepdims=True) - 1e-9
        v = [Fraction(0)] * n
        for k in range(5):
            q = [[Fraction(0)] * 4 for _ in range(n)]
            for s in set(range(n)) - ends:
                for a in range(4):
                    for e in range(4):
                        t = cliff_move(s, e, nrow, ncol)
                        reward = Fraction(c["fall"] if t in cliff else c["step"])
                        q[s][a] += (1 - slip if e == a else slip / 3) * (reward + (0 if t in ends else gamma * v[t]))
                top = [a for a in range(4) if q[s][a] == max(q[s])]
                assert run["policies"][k][s] == top[0]
                assert run["wrong_cells"][k][s] == (not optimal[s, top].any())
                assert run["tie_cells"][k][s] == (optimal[s, top].any() and not optimal[s, top].all())
            v = [max(row) for row in q]


@app.function
def test_without_slip_a_cell_ties_until_the_goal_is_in_reach():
    # From V_0 = 0 without slip, V_k(s) sees only k steps ahead. A cell more than k steps from the goal sees
    # the same value behind every safe move, so a best and a worse move tie. The distances come from a
    # breadth-first search over the grid rules, not from the arrays of cliff_walking().
    c = cliff_settings()
    nrow, ncol = c["nrow"], c["ncol"]
    goal, cliff = nrow * ncol - 1, set(range((nrow - 1) * ncol + 1, nrow * ncol - 1))
    dist, todo = {goal: 0}, [goal]
    while todo:
        s = todo.pop(0)
        for t in range(nrow * ncol):
            if t not in dist and t not in cliff and t != goal and s in {cliff_move(t, a, nrow, ncol) for a in range(4)}:
                dist[t] = dist[s] + 1
                todo.append(t)
    for gamma in (0.5, 0.9):
        run = greedy_run(0.0, gamma, 20, c["theta"])
        for k in range(21):
            far = np.array([t in dist and t != goal and dist[t] > k for t in range(nrow * ncol)])
            assert np.array_equal(run["tie_cells"][k], far)
        assert run["settled"] == max(dist.values())
        # V_k adds up min(k, d) step costs, so the farthest cell, D steps from the goal, has the largest error:
        # e_k = (gamma^k - gamma^D) / (1 - gamma) for k <= D, and 0 after. So the first ratios stay near gamma.
        top, k = max(dist.values()), np.arange(21)
        tail = (gamma ** np.minimum(k, top) - gamma**top) / (1.0 - gamma)
        assert np.allclose(run["errors"], tail, rtol=0, atol=1e-12)
        assert np.all(run["errors"][1:6] / run["errors"][:5] > 0.9 * gamma)


@app.function
def test_with_slip_and_a_low_gamma_the_optimal_policy_stays_in_the_corner():
    # The optimal route from S ends in the top-left corner, and its action there bumps into the wall.
    # Staying costs the geometric sum 1 / (1 - gamma) within 2 %. A walk along the top row to G pays fewer step
    # costs but more fall costs, and it loses in total. The split into step and fall costs uses the grid rules, not R.
    c = cliff_settings()
    for slip, gamma in [(0.1, 0.5), (0.2, 0.5), (0.2, 0.7)]:
        mdp = cliff_walking(slip)
        v_star, pi, _ = policy_iteration(mdp, gamma)
        nrow, ncol, n = mdp["nrow"], mdp["ncol"], len(v_star)
        assert route(mdp, pi)[-1] == 0 and cliff_move(0, pi[0], nrow, ncol) == 0
        assert greedy_run(slip, gamma, 2, c["theta"])["stays"]
        walk = np.zeros(n, dtype=int)  # up
        walk[: ncol - 1] = 3  # right along the top row
        walk[ncol - 1 :: ncol] = 1  # down the last column
        assert route(mdp, walk)[-1] == mdp["goal"]
        parts = []
        for policy in (pi, walk):
            step, fall = np.zeros(n), np.zeros(n)
            for s in np.nonzero(~mdp["terminal"])[0]:
                for e in range(4):
                    p = 1.0 - slip if e == policy[s] else slip / 3.0
                    if mdp["cliff"][cliff_move(s, e, nrow, ncol)]:
                        fall[s] += p * c["fall"]
                    else:
                        step[s] += p * c["step"]
            a = np.eye(n) - gamma * policy_model(mdp, policy)[0]
            parts.append((np.linalg.solve(a, step)[0], np.linalg.solve(a, fall)[0]))
        (stay_step, stay_fall), (walk_step, walk_fall) = parts
        assert abs(stay_step + stay_fall - v_star[0]) < 1e-9 and abs(v_star[0] * (1.0 - gamma) + 1.0) < 0.02
        assert walk_step > stay_step and walk_fall < stay_fall and walk_step + walk_fall < v_star[0] - 1e-9
    # Task 2 of section 2 (gamma 0.9, slip 0.2): there the optimal route reaches G.
    assert not greedy_run(do_cases()["slips"][1], 0.9, 2, c["theta"])["stays"]


@app.function
def test_tex_num_reads_back():
    # Parse each output back: it keeps 3 significant digits, and a mantissa lies in [1, 10). Seeded cases.
    rng = np.random.default_rng(14)
    cases = list(10 ** rng.uniform(-12, 8, 400) * rng.choice([-1.0, 1.0], 400)) + [9.9996e-4, -9.99996e-6, 0.0, 99999.7]
    for x in cases:
        text = tex_num(x)
        if r"\cdot" in text:
            mant, exp = text.split(r" \cdot 10^")
            value = float(mant) * 10.0 ** int(exp.strip("{}"))
            assert 1.0 <= abs(float(mant)) < 10.0
        else:
            value = float(text)
        assert abs(value - x) <= 5e-3 * abs(x)
    assert tex_num(9.9996e-4) == r"1 \cdot 10^{-3}"


@app.function
def test_sweeps_needed_matches_a_loop():
    # 300 random cases against a plain loop. The seed fixes the cases, so the test cannot fail at random.
    rng = np.random.default_rng(13)
    for _ in range(300):
        e0, gamma, tol = 10 ** rng.uniform(-2, 3), rng.uniform(0.3, 0.995), 10 ** rng.uniform(-6, 1)
        k = 0
        while gamma**k * e0 > tol:
            k += 1
        assert sweeps_needed(e0, gamma, tol) == k
        # The rule of thumb uses 1 - gamma < -ln(gamma), so it never gives fewer sweeps than the bound needs, minus 1.
        assert rule_of_thumb_sweeps(e0, gamma, tol) > k - 1 or e0 <= tol
    case = teach_back_case()
    assert sweeps_needed(case["e0"], case["gamma"], case["theta"]) == 88  # the teach-back answer
    assert abs(rule_of_thumb_sweeps(case["e0"], case["gamma"], case["theta"]) - 92.103) < 1e-3  # its estimate


@app.function
def test_policy_iteration_improves_every_round():
    for mdp, gamma in [(cliff_walking(0.1), 0.9), (cliff_walking(0.3), 0.99), (random_mdp(8, 6, 3), 0.9)]:
        v_star, _, tables = policy_iteration(mdp, gamma)
        for before, after in zip(tables[:-1], tables[1:]):
            assert np.all(after >= before - 1e-9)
        assert sup_norm(backup(mdp, v_star, gamma) - v_star) < 1e-9  # V* = T V*


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Footing: three halvings of 8 give 1 (one halving gives 4), the backup
    # -1 + 0.9 * 10 = 8 on a two-state task, the max norm 5 of the gaps (3, -5, 1).
    assert sweeps_needed(8.0, 0.5, 1.0) == 3 and sweeps_needed(8.0, 0.5, 4.0) == 1
    P = np.zeros((2, 1, 2))
    P[0, 0, 1] = P[1, 0, 1] = 1.0
    tiny = {"P": P, "R": np.array([[-1.0], [0.0]]), "allowed": np.ones((2, 1), dtype=bool),
            "terminal": np.zeros(2, dtype=bool)}
    assert abs(backup(tiny, np.array([0.0, 10.0]), 0.9)[0] - 8.0) < 1e-12
    assert sup_norm([3.0, -5.0, 1.0]) == 5.0
    # Section 1: the bound 0.9^10 * 10 = 3.49 drops below 3.5 at sweep 10; from (16, 60) one state's error rises.
    assert abs(10.0 * 0.9**10 - 3.49) < 5e-3 and sweeps_needed(10.0, 0.9, 3.5) == 10
    run = contraction_run(0.9, (16, 60), 1, 1e-3)
    per_state = np.abs(run["tables"] - run["v_star"])
    assert np.allclose(per_state[:, 0], [0.95, 7.37], atol=5e-3) and np.allclose(run["errors"], [44.7, 39.7], atol=0.05)
    # Section 2: at slip 0.1 and gamma 0.9 the policy settles at sweep 14 with the error 0.97, before the gap guarantee.
    run = greedy_run(0.1, 0.9, 80, 1e-3)
    assert run["settled"] == 14 < run["gap_sweeps"] and abs(run["errors"][14] - 0.97) < 5e-3
    # Slip 0.01, gamma 0.5: the stop rule fires at sweep 11 with 4 wrong cells; the policy settles at sweep 14.
    run = greedy_run(0.01, 0.5, 60, 1e-3)
    assert run["stop"] == 11 and run["stop_wrong"] == 4 and run["settled"] == 14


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _c = cliff_settings()
    mo.md(rf"""
    # Value iteration and policy iteration: the contraction

    A robot that plans with a known model turns rewards into values, and values into moves.
    Value iteration repeats one Bellman sweep until the values stop moving.
    Policy iteration evaluates a policy, then makes it greedy, and repeats.
    This notebook shows why both methods converge. Each Bellman sweep multiplies the error by $\gamma$ or less.
    Each greedy step never makes a policy worse.

    | Where this idea lives in the repository | File |
    |---|---|
    | Exercise 1: `PolicyIteration` and `ValueIteration` with open `TODO` blocks | [`reinforcement_learning/exercises/ex1_mdp.py`](../../reinforcement_learning/exercises/ex1_mdp.py) |
    | Cliff Walking: the model `P[s][a]` with a slip chance | [`reinforcement_learning/envs/grid_world.py`](../../reinforcement_learning/envs/grid_world.py) |
    | The value iteration run: $\gamma = {_c["gamma"]}$, $\theta = {_c["theta"]}$ | [`reinforcement_learning/scripts/run_value_iteration.py`](../../reinforcement_learning/scripts/run_value_iteration.py) |
    | The policy iteration run: the same $\gamma$ and $\theta$ | [`reinforcement_learning/scripts/run_policy_iteration.py`](../../reinforcement_learning/scripts/run_policy_iteration.py) |
    | Exercise 1 in the lesson, with its teach-back questions | [`reinforcement_learning/README.md`, Exercise 1](../../reinforcement_learning/README.md#exercise-1-dynamic-programming-in-cliff-walking) |

    Notation: a value table $V$ holds one number per state $s$. The max norm $\lVert x \rVert_\infty = \max_s |x(s)|$ is the largest gap.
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
    _p = robot_parameters()
    mo.md(rf"""
    ## 1. One sweep shrinks the largest gap by $\gamma$ or less

    Value iteration starts from any guess $V_0$ and repeats one sweep, the Bellman backup $T$:

    $$(TV)(s) = \max_a \sum_{{s'}} P(s' \mid s,a)\,\big(r(s,a,s') + \gamma\,V(s')\big).$$

    Why should the sweeps settle, and why at the right table? Compare what one sweep does to two tables $U$ and $V$.
    Each new value is a max over averages. The chances are weights of zero or more that add up to one (T1).
    So an average never widens a gap, and a max never widens it either (T2).
    Only the factor $\gamma$ is left. One sweep multiplies the largest gap by $\gamma$ or less:
    $\lVert TU - TV \rVert_\infty \le \gamma\,\lVert U - V \rVert_\infty$.
    The optimal table does not move, $V^* = TV^*$ (T3), so each sweep multiplies the distance to $V^*$ by $\gamma$ or less.
    Write $e_j = \lVert V_j - V^* \rVert_\infty$ for the error after $j$ sweeps. Then $e_k \le \gamma^k e_0$.
    For $\gamma$ near 1, this bound reaches a tolerance $\theta$ after about $\ln(e_0/\theta)/(1-\gamma)$ sweeps, because $-\ln\gamma \approx 1-\gamma$.
    Sources: Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd ed., section 4.4; Szepesvári, *Algorithms for Reinforcement Learning*, appendix A.

    The recycling robot of Sutton and Barto, example 3.3, has a high and a low battery state.
    The book keeps most of its numbers as symbols, so this notebook picks values.
    Search earns {_p["r_search"]:g} and wait earns {_p["r_wait"]:g}; recharge, in the low state only, earns nothing.
    A search drains a high battery with probability {1 - _p["alpha"]:g}.
    On a low battery a search fails with probability {1 - _p["beta"]:g}: a rescue costs {-_p["r_rescue"]:g} and recharges the robot.
    A value table is then one point $(V(\text{{high}}), V(\text{{low}}))$ in the plane.
    Drag the colored numbers sideways, or click one to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    shrink = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\lVert V_{\note{kk}{\tangle{k}}} - V^* \rVert_\infty &\le {\note{g}{\tangle{gamma}}}^{\tangle{k}}\,\lVert V_0 - V^* \rVert_\infty \\"
                r"V_0(\text{high}) = \note{h}{\tangle{vh}}, &\quad V_0(\text{low}) = \note{l}{\tangle{vl}}"
                r"\end{aligned}"
            ),
            parameters={
                "gamma": {"value": 0.9, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
                "k": {"value": 10, "min_value": 0, "max_value": 100, "step": 1, "digits": 0, "pixels_per_step": 4, "color": MODEL},
                "vh": {"value": 0, "min_value": -60, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
                "vl": {"value": 0, "min_value": -60, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "kk": "sweeps done so far",
                "g": "discount: shrink per sweep",
                "h": "start guess for a high battery",
                "l": "start guess for a low battery",
            },
            theme="light",
        )
    )
    return (shrink,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shrink):
    _v, _v0 = shrink.values, shrink.committed_values
    _k, _theta, _n = int(round(_v["k"])), cliff_settings()["theta"], 100
    robot_run = contraction_run(_v["gamma"], (_v["vh"], _v["vl"]), _n, _theta)
    # committed_values differ from values only during a drag. Then dashed gray shows the run before the drag.
    _old = contraction_run(_v0["gamma"], (_v0["vh"], _v0["vl"]), _n, _theta) if _v0 != _v else None
    _tables, _vs, _bounds = robot_run["tables"], robot_run["v_star"], robot_run["bounds"]
    # A square window around everything that the plane shows, so one unit has the same length on both axes.
    _parts = [_tables, [_vs - _bounds[0], _vs + _bounds[0]]]
    if _old is not None:
        _parts += [_old["tables"], [_old["v_star"]]]
    _pts = np.vstack(_parts)
    _lo, _hi = _pts.min(axis=0), _pts.max(axis=0)
    _mid, _half = (_lo + _hi) / 2.0, float(np.max(_hi - _lo)) / 2.0 * 1.06 + 0.5
    # At most 41 squares, spread evenly over the sweeps 0..k. The last one, drawn bold, belongs to k.
    _js = np.unique(np.linspace(0, _k, min(_k, 40) + 1).round().astype(int))
    _squares = [{"x1": _vs[0] - b, "x2": _vs[0] + b, "y1": _vs[1] - b, "y2": _vs[1] + b} for b in _bounds[_js]]
    plane_plot = ObservablePlot(
        """
        Plot.plot({
            width: 290, height: 290, marginLeft: 46, marginRight: 10, marginTop: 24, marginBottom: 32,
            x: { domain: dx, grid: true, label: "V(high) →" },
            y: { domain: dy, grid: true, label: "↑ V(low)" },
            marks: [
                Plot.rect(squares, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#6f5cbd", strokeOpacity: 0.35 }),
                Plot.rect(squares.slice(-1), { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#6f5cbd", strokeWidth: 2.5, fill: "#6f5cbd", fillOpacity: 0.07 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(later, { x: "x", y: "y", stroke: "#246bce", strokeOpacity: 0.25 }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5 }),
                Plot.dot(path, { x: "x", y: "y", fill: "#246bce", r: 2.5 }),
                Plot.dot(path.slice(-1), { x: "x", y: "y", fill: "#246bce", stroke: "white", r: 6 }),
                Plot.text(path.slice(0, 1), { x: "x", y: "y", text: () => "V₀", dx: 10, dy: 9, textAnchor: "start", fill: "#246bce" }),
                Plot.dot(star, { x: "x", y: "y", fill: "#222222", r: 5 }),
                Plot.text(star, { x: "x", y: "y", text: () => "V*", dx: 14, dy: -8, fill: "#222222" }),
            ],
        })
        """,
        variables={
            "dx": [float(_mid[0] - _half), float(_mid[0] + _half)],
            "dy": [float(_mid[1] - _half), float(_mid[1] + _half)],
            "squares": [{key: float(val) for key, val in sq.items()} for sq in _squares],
            "path": [{"x": float(a), "y": float(b)} for a, b in _tables[: _k + 1]],
            "later": [{"x": float(a), "y": float(b)} for a, b in _tables[_k:]],
            "before": [] if _old is None else [{"x": float(a), "y": float(b)} for a, b in _old["tables"]],
            "star": [{"x": float(_vs[0]), "y": float(_vs[1])}],
        },
        width=290,
        height=290,
    )
    _errs = [{"j": j, "e": float(e)} for j, e in enumerate(robot_run["errors"]) if e > 1e-12]
    _bound = [{"j": j, "b": float(b)} for j, b in enumerate(_bounds) if b > 1e-12]
    _before = [] if _old is None else [{"j": j, "e": float(e)} for j, e in enumerate(_old["errors"]) if e > 1e-12]
    # theta / 10 keeps one decade of space below the theta line.
    _ydom, _yticks = decade_ticks([_theta / 10.0] + [r["e"] for r in _errs + _before] + [r["b"] for r in _bound])
    _stop = robot_run["stop"]
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width: 390, height: 290, marginLeft: 50, marginRight: 12, marginTop: 30, marginBottom: 32,
            x: { domain: [0, n], label: "sweep j →" },
            y: { type: "log", domain: ydom, ticks: yticks, grid: true, label: "↑ error ‖V − V*‖∞",
                 tickFormat: (d) => { const e = Math.round(Math.log10(d)); return e === 0 ? "1" : e === 1 ? "10" : "10" + String(e).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]); } },
            marks: [
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeWidth: 1.5, strokeOpacity: 0.8 }),
                Plot.ruleX(stop <= n ? [stop] : [], { stroke: "#444444", strokeDasharray: "1,3" }),
                Plot.text([0], { x: stop <= n ? stop : n, y: ydom[1], text: () => stopLabel, dx: -4, dy: 8, textAnchor: "end", fill: "#444444" }),
                Plot.ruleY([theta], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.text([theta], { x: 0, y: (d) => d, text: () => "θ", dx: 5, dy: -8, textAnchor: "start", fill: "#444444" }),
                Plot.line(bound, { x: "j", y: "b", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(before, { x: "j", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot(errs, { x: "j", y: "e", fill: "#b45b1b", r: 2 }),
            ],
        })
        """,
        variables={"n": _n, "k": _k, "stop": _stop, "stopLabel": "stop" if _stop <= _n else f"stop at sweep {_stop} →",
                   "theta": _theta, "ydom": _ydom, "yticks": _yticks, "bound": _bound, "errs": _errs, "before": _before},
        width=390,
        height=290,
    )
    _e, _b = robot_run["errors"][_k], _bounds[_k]
    _at_k = rf"$e_k = {tex_num(_e)} \le {tex_num(_b)}$" if _b > 1e-12 else r"both $e_k$ and its bound are below $10^{-12}$, the round-off level"
    _stop_note = (
        "The dotted gray line marks the stop rule of the Observe text."
        if _stop <= _n
        else f"The stop rule of the Observe text fires at sweep {_stop}, to the right of the plot."
    )
    mo.vstack(
        [
            shrink,
            mo.hstack([plane_plot, error_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: blue dots are the tables $V_j$, the black dot is $V^* = ({_vs[0]:.2f}, {_vs[1]:.2f})$. Outside a drag, the window centers on $V^*$.
                Purple squares hold all tables within $\gamma^j e_0$ of $V^*$ for sweeps $j \le k$, with $e_0 = {_bounds[0]:.2f}$.
                The bold square belongs to $k = {_k}$.
                Right: the error $e_j$ (orange) under the bound $\gamma^j e_0$ (purple). At sweep $k$: {_at_k}.
                {_stop_note} While you drag, dashed gray shows the run before the drag.
                """
            ),
        ],
        gap=0.5,
    )
    return (robot_run,)


@app.cell(hide_code=True)
def _(mo, robot_run, shrink):
    _g, _theta, _case = shrink.values["gamma"], cliff_settings()["theta"], do_cases()
    _g1, _g2 = _case["gammas"]
    _start = (shrink.values["vh"], shrink.values["vl"])
    _n1, _e1 = robot_bound_sweeps(_g1, _start, _theta)
    _n2, _e2 = robot_bound_sweeps(_g2, _start, _theta)
    _t, _vs, _err = robot_run["tables"], robot_run["v_star"], robot_run["errors"]
    _d0, _d1 = np.abs(_t[0] - _vs), np.abs(_t[1] - _vs)
    mo.md(rf"""
    **Analogy.** A copier prints each copy at $\gamma$ of the width of its original, or smaller. The copy may also bend.
    Here each point of the picture is one value table, and one sweep makes one copy.
    One copy of the purple square of sweep $j$ fits inside the square of sweep $j+1$. Copy after copy, every picture shrinks to one dot, $V^*$.

    **Do.** Predict first, then drag to check:

    1. Drag $\gamma$ from {_g1:.2f} to {_g2:.2f}. Does the bound need about ten times more sweeps, or more?
    2. Move $V_0$ far away, for example to ${_case["far_v0"]}$. Do the coordinates of $V^*$ in the caption change?
    3. Can one sweep raise the largest error? Can it raise the error of one state? Try $V_0 = {_case["bend_v0"]}$.

    **Observe.** The largest one-sweep ratio $e_j / e_{{j-1}}$ is ${robot_run["max_ratio"]:.3f}$, never above $\gamma = {_g:.2f}$.
    In the first sweep, the error of the high state goes from ${_d0[0]:.3f}$ to ${_d1[0]:.3f}$.
    The error of the low state goes from ${_d0[1]:.3f}$ to ${_d1[1]:.3f}$, and the largest error from ${_err[0]:.3f}$ to ${_err[1]:.3f}$.
    To reach $\theta = {_theta}$, the bound needs {robot_run["bound_sweeps"]} sweeps, and the real run needs {robot_run["first_below"]}.
    From this $V_0$, the bound needs {_n1} sweeps at $\gamma = {_g1:.2f}$ and {_n2} at $\gamma = {_g2:.2f}$: {_n2 / _n1:.1f} times more.
    The ratio $\ln {_g1:.2f} / \ln {_g2:.2f} = {math.log(_g1) / math.log(_g2):.1f}$ is one factor of it.
    The other factor comes from $e_0$, which grows from ${_e1:.2f}$ to ${_e2:.2f}$.
    `ex1_mdp.py` leaves its convergence check as a `TODO`. The usual rule stops when no value changes by $\theta$ or more.
    This stop rule fires at sweep {robot_run["stop"]}.
    There the error is ${tex_num(robot_run["stop_error"])}$, below $\gamma\theta/(1-\gamma) = {tex_num(robot_run["stop_bound"])}$.
    The best action in the low state is {["search", "wait", "recharge"][int(robot_run["policy"][1])]}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_contraction = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_contraction])
    return (check_contraction,)


@app.cell(hide_code=True)
def _(check_contraction, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_contraction.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = cliff_settings()
    mo.md(rf"""
    ## 2. Act greedily: $\pi(s) = \arg\max_a Q(s, a)$

    The robot needs a move in every cell, but a value table holds only numbers.
    One rule turns values into moves: score every action, then pick the best.

    $$Q(s,a) = \sum_{{s'}} P(s' \mid s,a)\,\big(r(s,a,s') + \gamma\,V(s')\big), \qquad \pi(s) = \arg\max_a Q(s,a).$$

    Value iteration applies the rule once, at the end. Policy iteration applies it in every round, after it evaluates the current policy.
    Must the values converge before the moves are right? The rule needs only the order of the Q-values, not their exact size (T4).
    Section 1 bounds how far the values can still move, so it also bounds when the order is safe.
    When several actions share the top value, the first of them wins, in the order up, down, left, right.
    The action gap $\Delta$ is the smallest step, in any cell, from the best $Q^*$-value down to a worse one.
    Sources: Sutton and Barto, sections 4.2 and 4.3 and example 6.6; Singh and Yee (1994) for the loss bound.
    Farahmand (2011), *Action-Gap Phenomenon in Reinforcement Learning*, NeurIPS, studies the action gap.

    The grid is Cliff Walking from exercise 1: {_c["nrow"]} by {_c["ncol"]} cells with a cliff along the bottom edge.
    A step costs {-_c["step"]:g}. A fall costs {-_c["fall"]:g} and ends the episode, as the goal $G$ does.
    Example 6.6 of the book differs. There a fall sends the robot back to the start, without slip or discount.
    With the chance "slip", a move goes in one of the other three directions. Value iteration starts from $V_0 = 0$, as in `ex1_mdp.py`.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    act = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"Q_k(s,a) &= \textstyle\sum_{s'} P(s' \mid s,a)\,\big(r(s,a,s') + {\note{g}{\tangle{gamma}}}\,V_k(s')\big) \\"
                r"\pi_k(s) &= \arg\max_a Q_k(s,a),\quad k = \note{kk}{\tangle{k}},\ \ \text{slip} = \note{sl}{\tangle{slip}}"
                r"\end{aligned}"
            ),
            parameters={
                "gamma": {"value": 0.9, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
                "k": {"value": 6, "min_value": 0, "max_value": 60, "step": 1, "digits": 0, "pixels_per_step": 4, "color": MODEL},
                "slip": {"value": 0.1, "min_value": 0.0, "max_value": 0.3, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "g": "discount of the next value",
                "kk": "sweeps done so far",
                "sl": "chance that the move slips",
            },
            theme="light",
        )
    )
    return (act,)


@app.cell(hide_code=True)
def _(ObservablePlot, act, mo):
    _v, _v0 = act.values, act.committed_values
    _k, _c = int(round(_v["k"])), cliff_settings()
    cliff_run = greedy_run(_v["slip"], _v["gamma"], 60, _c["theta"])
    # committed_values differ from values only during a drag. Then dashed gray shows the run before the drag.
    _old = greedy_run(_v0["slip"], _v0["gamma"], 60, _c["theta"]) if _v0 != _v else None
    _mdp, _vk = cliff_run["mdp"], cliff_run["tables"][_k]
    _pi, _bad, _tie = cliff_run["policies"][_k], cliff_run["wrong_cells"][_k], cliff_run["tie_cells"][_k]
    _ncol = _mdp["ncol"]
    _route = route(_mdp, _pi)
    _low = float(np.min(cliff_run["v_star"][~_mdp["terminal"]]))
    _glyph = ["↑", "↓", "←", "→"]
    _cells, _ok, _wrong, _boxes, _ties, _corner_ok, _corner_wrong = [], [], [], [], [], [], []
    for _s in range(len(_vk)):
        _row, _col = divmod(_s, _ncol)
        if _mdp["terminal"][_s]:
            continue
        _box = {"x1": _col - 0.5, "x2": _col + 0.5, "y1": _row - 0.5, "y2": _row + 0.5}
        # Darker blue: a higher value V_k(s). V_0 = 0 is the top of the scale, the lowest V* its bottom.
        _cells.append({**_box, "op": 0.06 + 0.4 * (float(_vk[_s]) - _low) / (0.0 - _low)})
        if _bad[_s]:
            _boxes.append(_box)
        elif _tie[_s]:
            _ties.append(_box)
        _mark = {"x": _col, "y": _row, "t": _glyph[int(_pi[_s])]}
        if _s not in _route:
            (_wrong if _bad[_s] else _ok).append(_mark)
        elif _bad[_s] or _tie[_s] or _s == _route[-1]:
            # On the blue route, the arrow of a marked cell sits in its upper right corner. So does the arrow of
            # the last cell when the route stops before an end (terminal cells never reach this line).
            (_corner_wrong if _bad[_s] else _corner_ok).append({**_mark, "x": _col + 0.3, "y": _row - 0.27})
    _steps = [{"x1": a % _ncol, "y1": a // _ncol, "x2": b % _ncol, "y2": b // _ncol} for a, b in zip(_route[:-1], _route[1:])]
    _old_route = [] if _old is None else route(_old["mdp"], _old["policies"][int(round(_v0["k"]))])
    grid_plot = ObservablePlot(
        """
        Plot.plot({
            width: 600, height: 208, margin: 6,
            x: { domain: [-0.5, 11.5], axis: null },
            y: { domain: [3.5, -0.5], axis: null },
            marks: [
                Plot.rect(cells, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#246bce", fillOpacity: "op", inset: 1 }),
                Plot.rect([0], { x1: 0.5, x2: 10.5, y1: 2.5, y2: 3.5, fill: "#444444", inset: 1 }),
                Plot.rect([0], { x1: 10.5, x2: 11.5, y1: 2.5, y2: 3.5, fill: "#147a68", inset: 1 }),
                Plot.rect(ties, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#444444", strokeWidth: 2, strokeDasharray: "4,3", inset: 3 }),
                Plot.rect(boxes, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#b45b1b", strokeWidth: 2.5, inset: 3 }),
                Plot.text(ok, { x: "x", y: "y", text: "t", fontSize: 18, fill: "#444444" }),
                Plot.text(wrong, { x: "x", y: "y", text: "t", fontSize: 18, fontWeight: "bold", fill: "#b45b1b" }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.arrow(steps, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 3, headLength: 9, insetEnd: 4 }),
                Plot.text(cornerOk, { x: "x", y: "y", text: "t", fontSize: 13, fill: "#444444" }),
                Plot.text(cornerWrong, { x: "x", y: "y", text: "t", fontSize: 13, fontWeight: "bold", fill: "#b45b1b" }),
                Plot.text([0], { x: 5.5, y: 3, text: () => "cliff", fill: "white", fontSize: 13 }),
                Plot.text([0], { x: 11, y: 3, text: () => "G", fill: "white", fontSize: 15, fontWeight: "bold" }),
                Plot.text([0], { x: -0.3, y: 3.3, text: () => "S", fill: "#246bce", fontSize: 12, fontWeight: "bold" }),
            ],
        })
        """,
        variables={
            "cells": _cells,
            "boxes": _boxes,
            "ties": _ties,
            "ok": _ok,
            "wrong": _wrong,
            "cornerOk": _corner_ok,
            "cornerWrong": _corner_wrong,
            "steps": _steps,
            "before": [{"x": s % _ncol, "y": s // _ncol} for s in _old_route],
        },
        width=600,
        height=208,
    )
    _n = len(cliff_run["errors"]) - 1
    _e0 = float(cliff_run["errors"][0])
    _vi = [{"j": j, "e": float(e)} for j, e in enumerate(cliff_run["errors"]) if e > 1e-12]
    _pi_rows = [{"j": i, "e": float(e)} for i, e in enumerate(cliff_run["pi_errors"], start=1) if e > 1e-12]
    _bound = [{"j": j, "b": _e0 * _v["gamma"] ** j} for j in range(_n + 1) if _e0 * _v["gamma"] ** j > 1e-12]
    _ydom, _yticks = decade_ticks([r["e"] for r in _vi + _pi_rows] + [r["b"] for r in _bound])
    error_curves = ObservablePlot(
        """
        Plot.plot({
            width: 320, height: 185, marginLeft: 46, marginTop: 28,
            x: { domain: [0, n], label: "sweep k or evaluation i →" },
            y: { type: "log", domain: ydom, ticks: yticks, grid: true, label: "↑ error ‖V − V*‖∞",
                 tickFormat: (d) => { const e = Math.round(Math.log10(d)); return e === 0 ? "1" : e === 1 ? "10" : "10" + String(e).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]); } },
            marks: [
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeWidth: 1.5, strokeOpacity: 0.8 }),
                Plot.line(bound, { x: "j", y: "b", stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(vi, { x: "j", y: "e", stroke: "#b45b1b" }),
                Plot.dot(vi, { x: "j", y: "e", fill: "#b45b1b", r: 2 }),
                Plot.line(pi, { x: "j", y: "e", stroke: "#444444", strokeOpacity: 0.6 }),
                Plot.dot(pi, { x: "j", y: "e", symbol: "square", stroke: "#444444", strokeWidth: 1.5, fill: "none", r: 3.5 }),
            ],
        })
        """,
        variables={"n": _n, "k": _k, "ydom": _ydom, "yticks": _yticks, "bound": _bound, "vi": _vi, "pi": _pi_rows},
        width=320,
        height=185,
    )
    wrong_plot = ObservablePlot(
        """
        Plot.plot({
            width: 320, height: 185, marginTop: 28,
            x: { domain: [0, n], label: "sweep k →" },
            y: { grid: true, label: "↑ wrong cells (orange), ties (gray)" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeWidth: 1.5, strokeOpacity: 0.8 }),
                Plot.line(before, { x: "j", y: "w", stroke: "#888888", strokeDasharray: "4,4", curve: "step-after" }),
                Plot.line(ties, { x: "j", y: "w", stroke: "#444444", strokeWidth: 1.5, curve: "step-after" }),
                Plot.line(rows, { x: "j", y: "w", stroke: "#b45b1b", strokeWidth: 2, curve: "step-after" }),
            ],
        })
        """,
        variables={
            "n": _n,
            "k": _k,
            "rows": [{"j": j, "w": int(w)} for j, w in enumerate(cliff_run["wrong"])],
            "ties": [{"j": j, "w": int(w)} for j, w in enumerate(cliff_run["ties"])],
            "before": [] if _old is None else [{"j": j, "w": int(w)} for j, w in enumerate(_old["wrong"])],
        },
        width=320,
        height=185,
    )
    if cliff_run["rate"] > 1e-9 or cliff_run["exact"] is None:
        _rate = (
            rf"In the long run each sweep multiplies the error by $\gamma\rho = {cliff_run['rate']:.3f}$, "
            + (rf"close to $\gamma = {_v['gamma']:.2f}$." if cliff_run["stays"] else rf"not by $\gamma = {_v['gamma']:.2f}$.")
            + r" The derivation on the error rate shows why."
        )
        if cliff_run["stays"]:
            _rate += rf" The optimal route from $S$ ends in the top-left corner, so $\rho$ is close to 1: $1 - \rho = {tex_num(1.0 - cliff_run['rho'])}$."
        _rate += rf" The last {cliff_run['late_span']} sweeps above $10^{{-9}}$ multiply it by {cliff_run['late']:.3f} per sweep on average."
        if cliff_run["rate"] > 0.0 and abs(cliff_run["late"] / cliff_run["rate"] - 1.0) > 0.1:
            _first = r"the error reaches $10^{-9}$ first" if cliff_run["errors"][-1] <= 1e-9 else "the run ends first"
            _rate += rf" They differ because the ratio $e_k/e_{{k-1}}$ needs many sweeps to settle at $\gamma\rho$, and {_first}."
            if cliff_run["late_top"] > 0.9 * _v["gamma"]:
                _rate += rf" These sweeps still include early ones, with ratios up to {cliff_run['late_top']:.3f}, close to $\gamma$."
    else:
        _rate = rf"Without slip every route has a fixed length, so the error falls below $10^{{-9}}$ at sweep {cliff_run['exact']}."
    _evals = len(cliff_run["pi_errors"])
    mo.vstack(
        [
            act,
            grid_plot,
            mo.hstack([error_curves, wrong_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Grid: darker blue is a higher $V_k(s)$. Blue arrows trace $\pi_k$ from $S$ without slips.
                Gray arrows outside a box are optimal greedy actions. An orange box marks a wrong cell: all actions with the top $Q_k$-value are worse.
                A dashed gray box marks a tie of a best and a worse action. Its arrow shows the first of them.
                On the blue route, the arrow of a marked cell sits in its corner.
                If the route stops before $G$, its last cell gets a corner arrow too. That arrow points back to a visited cell or into a wall.
                Left: value iteration per sweep (orange), its bound $\gamma^k e_0$ (purple), and policy iteration per evaluation (gray squares).
                {_rate}
                Policy iteration hits $V^*$ exactly at evaluation {_evals}. Here each evaluation is one linear solve.
                With sweeps until no value changes by $\theta$, as the loop in `ex1_mdp.py` intends, the {_evals} evaluations take {cliff_run["pi_sweeps"]} sweeps.
                Value iteration stops after {cliff_run["stop"]} sweeps.
                Right: wrong cells (orange) and ties (gray) per sweep.
                While you drag, dashed gray shows the route (grid) and the wrong cells (right) before the drag.
                """
            ),
        ],
        gap=0.5,
    )
    return (cliff_run,)


@app.cell(hide_code=True)
def _(act, cliff_run, mo):
    _k, _g, _slip = int(round(act.values["k"])), act.values["gamma"], act.values["slip"]
    _case = do_cases()
    _e = float(cliff_run["errors"][_k])
    _loss = sup_norm(cliff_run["v_star"] - policy_value(cliff_run["mdp"], cliff_run["policies"][_k], _g))
    _loss = _loss if _loss > 1e-9 else 0.0  # below 1e-9 only round-off is left
    _last = len(cliff_run["errors"]) - 1
    _w, _t = int(cliff_run["wrong"][_k]), int(cliff_run["ties"][_k])
    _sw, _st = cliff_run["stop_wrong"], cliff_run["stop_ties"]
    _now = f"{_w} of {cliff_run['cells']} cells {'is' if _w == 1 else 'are'} wrong, and {_t} {'is a tie' if _t == 1 else 'are ties'}"
    _settled = (
        f"From sweep {cliff_run['settled']} on, no cell is wrong or a tie, so every greedy action is optimal."
        if cliff_run["settled"] is not None
        else f"At sweep {_last}, some cell is still wrong or a tie."
    )
    _early = (
        f" At that stop, {_sw} {'cell is' if _sw == 1 else 'cells are'} still wrong, and {_st} {'is a tie' if _st == 1 else 'are ties'}."
        if _sw or _st
        else ""
    )
    _horizon = (
        "Without slip, each sweep carries the value of the goal one cell further. "
        "A cell stays a tie while the goal lies more than $k$ steps away."
        if _slip < 1e-9
        else ""
    )
    _stay = (
        "Here even the optimal route from $S$ ends in the top-left corner, where the robot bumps into the wall. "
        f"Each step there costs {-cliff_settings()['step']:g}. "
        "A walk to $G$ would end these costs, but its risk of a fall costs more."
        if cliff_run["stays"]
        else ""
    )
    mo.md(rf"""
    **Analogy.** To find the tallest of three friends, you need no exact heights.
    A rough tape is enough while its error stays below half the height gap. The greedy rule needs only the order of the Q-values.
    When the tape shows two equal heights, you must pick one, and you can pick the shorter friend.

    **Do.** Predict first, then drag to check:

    1. Drag $k$ upward from 0. At which sweep does the last orange or gray box disappear?
    2. Drag $k$ to 40. Set slip to {_case["slips"][0]:.2f}, then to {_case["slips"][1]:.2f}. Does the blue route stay on the cliff edge?
    3. Set slip to {_case["stop_case"][0]:.2f} and $\gamma$ to {_case["stop_case"][1]:.2f}. Does the stop rule fire while some cell is still wrong?

    **Observe.** After $k = {_k}$ sweeps, {_now}. The error is $e_k = \lVert V_k - V^* \rVert_\infty = {tex_num(_e)}$.
    {_settled} The stop rule fires at sweep {cliff_run["stop"]}. {_early}
    In its worst cell, the greedy policy of $V_k$ loses ${tex_num(_loss)}$ against $V^*$.
    Singh and Yee guarantee at most $2\gamma e_k/(1-\gamma) = {tex_num(greedy_loss_bound(_e, _g))}$.
    With $\Delta = {tex_num(cliff_run["gap"], 2)}$, the derivation on greedy policies guarantees optimal actions from sweep {cliff_run["gap_sweeps"]} on.
    {_horizon}{_stay}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_greedy = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_greedy])
    return (check_greedy,)


@app.cell(hide_code=True)
def _(check_greedy, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_greedy.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = cliff_settings()
    mo.accordion(
        {
            "Derivation: the contraction and the stop rule": mo.vstack([mo.md(r"""
            #### One sweep shrinks the largest gap by $\gamma$ or less

            Why look at one state? The max norm takes the worst state, so a bound for each state is enough.
            Fix one state $s$. Let $a_1$ be the best action for $U$. Then
            $(TU)(s) - (TV)(s) \le Q_U(s,a_1) - Q_V(s,a_1)$, because $(TV)(s) \ge Q_V(s,a_1)$ (T2).
            Swap $U$ and $V$ for the other sign. Both action values share the reward, so it cancels:

            $$|(TU)(s) - (TV)(s)| \le \max_a \gamma \sum_{s'} P(s' \mid s,a)\,|U(s') - V(s')| \le \gamma\,\lVert U - V \rVert_\infty.$$

            The last step holds because the weights $P(s' \mid s,a)$ are zero or more and add up to one (T1).
            Take the largest left side over all states: $\lVert TU - TV \rVert_\infty \le \gamma\,\lVert U - V \rVert_\infty$.
            Why compare with $V^*$? The optimal table does not move under a sweep (T3).
            Now put $U = V_{k-1}$ and $V = V^*$, and use $V^* = TV^*$:

            $$\lVert V_k - V^* \rVert_\infty \le \gamma\,\lVert V_{k-1} - V^* \rVert_\infty \le \dots \le \gamma^k\,\lVert V_0 - V^* \rVert_\infty.$$

            Banach's fixed-point theorem adds that $V^*$ exists and is unique.
            A shift by a constant $c$ gives $T(V + c) = TV + \gamma c$, so no better factor than $\gamma$ holds in general.
            The tests `test_backup_is_a_gamma_contraction` and `test_errors_stay_below_the_bound` check both lines.

            The bound $\gamma^k e_0$ reaches a tolerance $\theta$ after $k = \lceil \ln(\theta/e_0) / \ln\gamma \rceil$ sweeps.
            For $\gamma$ near 1, $-\ln\gamma \approx 1-\gamma$, so $k \approx \ln(e_0/\theta)/(1-\gamma)$.
            This rule of thumb is a little high, because $-\ln\gamma > 1-\gamma$. The test `test_sweeps_needed_matches_a_loop` checks both.
            """), mo.md(rf"""
            #### The stop rule: no value changes by $\theta$ or more

            Why a rule on the last change? During a run $V^*$ is unknown, so the error itself cannot be measured.
            `ex1_mdp.py` leaves its convergence check as a `TODO`. The usual rule stops when one sweep changes no value by $\theta$ or more.
            Use the contraction once, then the triangle inequality:

            $$\lVert V_{{k+1}} - V^* \rVert_\infty \le \gamma\,\lVert V_k - V^* \rVert_\infty \le \gamma\,\big(\lVert V_k - V_{{k+1}} \rVert_\infty + \lVert V_{{k+1}} - V^* \rVert_\infty\big).$$

            Move the last term to the left: $\lVert V_{{k+1}} - V^* \rVert_\infty \le \frac{{\gamma}}{{1-\gamma}}\,\lVert V_{{k+1}} - V_k \rVert_\infty$.
            With $\gamma = {_c["gamma"]}$ and $\theta = {_c["theta"]}$, the error at the stop is at most ${stop_rule_error(_c["theta"], _c["gamma"]):.3f}$.
            A small last step does not mean a small error when $\gamma$ is close to one.
            Puterman, *Markov Decision Processes*, section 6.3, uses this rule. The test `test_stop_rule_bound` checks it on three tasks.
            The same bound holds for one evaluation by sweeps, because a fixed policy also gives a $\gamma$-contraction.
            """)]),
            "Derivation: greedy policies and policy iteration": mo.vstack([mo.md(r"""
            #### The greedy policy is right before the values are

            Why compare Q-values and not values? The greedy rule reads only the order of the Q-values (T4).
            Write $e_k = \lVert V_k - V^* \rVert_\infty$. The action values $Q_k$ of $V_k$ and $Q^*$ of $V^*$ differ by at most $\gamma e_k$:

            $$|Q_k(s,a) - Q^*(s,a)| \le \gamma \sum_{s'} P(s' \mid s,a)\,|V_k(s') - V^*(s')| \le \gamma e_k.$$

            Let $\Delta$ be the smallest gap between the best action and a worse one.
            A worse action $b$ ties or beats a best action $a^*$ only if $Q^*(s,a^*) - \gamma e_k \le Q^*(s,b) + \gamma e_k$.
            That needs $\Delta \le 2\gamma e_k$. So for $e_k < \Delta/(2\gamma)$, every action with the top value is optimal.
            No tie rule can then pick a worse action.
            This notebook derives the bound $\Delta/(2\gamma)$ itself. Farahmand (2011) studies the same action-gap effect.
            Without a gap, Singh and Yee (1994) still bound the loss: $V^*(s) - V^{\pi}(s) \le 2\gamma e_k/(1-\gamma)$.
            The tests `test_greedy_policy_is_optimal_inside_the_gap` and `test_greedy_loss_stays_below_singh_yee` check both bounds.
            """), mo.md(r"""
            #### Policy iteration stops at $V^*$

            Why can a greedy step not hurt? Let $\pi'$ be greedy for $V^\pi$.
            The best action is at least as good as the average over $\pi$ (T2):
            $Q^\pi(s, \pi'(s)) \ge V^\pi(s)$ in every state.
            Follow $\pi'$ for one step and $\pi$ after that, then repeat the argument one step later.
            This is the policy improvement theorem: $V^{\pi'} \ge V^\pi$ (Sutton and Barto, section 4.2).
            A state changes its action only for a strictly better one, so its value rises and no policy comes back.
            A finite task has finitely many deterministic policies, so the loop stops.
            At the stop, $\pi$ is greedy for its own values: $V^\pi = TV^\pi$. The fixed point is unique, so $V^\pi = V^*$.
            The tests `test_policy_iteration_improves_every_round` and `test_policy_iteration_matches_brute_force` check this.
            """)]),
            "Derivation: the error rate on Cliff Walking": mo.md(r"""
            Why look beyond the bound $\gamma^k e_0$? It holds for every task, so it ignores what one task does.
            Once the greedy policy $\pi$ of $V_k$ is optimal, one sweep is $V_{k+1} = r_\pi + \gamma P_\pi V_k$.
            Here $r_\pi$ holds the expected rewards and $P_\pi$ the moves of $\pi$.
            The optimal table obeys the same equation, $V^* = r_\pi + \gamma P_\pi V^*$. Subtract the two lines:

            $$V_{k+1} - V^* = \gamma\,P_\pi\,(V_k - V^*).$$

            Value iteration starts at $V_0 = 0$, so the goal and the cliff cells keep $V_k = V^* = 0$.
            Their error stays 0. Only the moves between the other cells carry error.
            Call this part of $P_\pi$ the matrix $B$.
            Its spectral radius $\rho$, the largest $|\lambda|$, is below 1 when every cell can reach an end.
            Gelfand's formula, $\lVert B^k \rVert^{1/k} \to \rho$, then gives the long-run factor $\gamma\rho \le \gamma$ per sweep.
            The ratio $e_{k+1}/e_k$ comes near $\gamma\rho$ only when the parts of the other eigenvalues have faded, as $(|\lambda|/\rho)^k$.
            Before that, the ratio can stay near $\gamma$ for many sweeps.
            $V_k$ adds up the rewards of only $k$ steps, and from far cells the goal lies more steps away.
            Without slip, $e_k = (\gamma^k - \gamma^D)/(1-\gamma)$ exactly for $k \le D$, with $D$ the largest distance to $G$ in steps.
            Each move changes the color of the cell, as on a chessboard. Only a bump into a wall keeps it.
            With a small slip, bumps are rare, so $B$ also has an eigenvalue close to $-\rho$.
            Its error pattern flips sign each sweep, so single ratios go up and down.
            A mean over an even number of sweeps cancels most of this swing.
            This notebook derives the rate itself. Horn and Johnson, *Matrix Analysis*, section 5.6, prove Gelfand's formula.
            The recycling robot never stops: there $B = P_\pi$ and $\rho = 1$.
            For almost every start, its error then shrinks by $\gamma$ itself.
            The test `test_error_rate_matches_power_iteration_through_the_backup` checks $\gamma\rho$ against the real backup, the early sweeps and the swing.
            The test `test_without_slip_a_cell_ties_until_the_goal_is_in_reach` checks the error without slip.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _t = teach_back_case()
    _ratio = math.log(_t["theta"] / _t["e0"]) / math.log(_t["gamma"])
    _thumb = rule_of_thumb_sweeps(_t["e0"], _t["gamma"], _t["theta"])
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** Value iteration runs with $\gamma = {_t["gamma"]}$, and $V_0$ starts ${_t["e0"]:g}$ away from $V^*$.
            Use the rule of thumb of section 1: about how many sweeps does the bound need to reach $\theta = {_t["theta"]}$?
            Why can the greedy policy be optimal much earlier? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"""
                        The rule of thumb gives $\ln({_t["e0"]:g}/{_t["theta"]})/(1-{_t["gamma"]}) = {_thumb:.1f}$, so about {round(_thumb)} sweeps.
                        The exact bound needs $\gamma^k \cdot {_t["e0"]:g} \le {_t["theta"]}$, so $k \ge \ln({_t["theta"]}/{_t["e0"]:g}) / \ln {_t["gamma"]} = {_ratio:.2f}$.
                        That gives {sweeps_needed(_t["e0"], _t["gamma"], _t["theta"])} sweeps.
                        The rule of thumb is a little high, because $-\ln\gamma$ is a little larger than $1-\gamma$.
                        The greedy policy needs only the order of the Q-values.
                        Once $\lVert V_k - V^* \rVert_\infty < \Delta/(2\gamma)$, no worse action can tie or overtake the best one.
                        """
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the derivation on greedy policies.
            Then read Sutton and Barto, sections 4.3 and 4.4, and fill the `TODO` blocks of `ex1_mdp.py`.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
