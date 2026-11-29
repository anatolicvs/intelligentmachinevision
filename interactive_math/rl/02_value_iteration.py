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
    """Our numbers for the recycling robot of Sutton and Barto, example 3.3. The book keeps them as symbols."""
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
def greedy(mdp, V, gamma):
    """pi(s) = argmax over a of Q(s, a). On a tie the first action wins, as in numpy.argmax."""
    return q_table(mdp, V, gamma).argmax(axis=1)


@app.function
def policy_value(mdp, policy, gamma):
    """V^pi from the linear Bellman equation (I - gamma P_pi) V = R_pi.

    policy holds one action per state, or a table of action probabilities with one row per state.
    """
    n_states, n_actions = mdp["R"].shape
    policy = np.asarray(policy)
    probs = policy.astype(float) if policy.ndim == 2 else np.eye(n_actions)[policy]
    p_pi = np.einsum("sa,sat->st", probs, mdp["P"])
    r_pi = np.einsum("sa,sa->s", probs, mdp["R"])
    return np.linalg.solve(np.eye(n_states) - gamma * p_pi, r_pi)


@app.function
def policy_iteration(mdp, gamma, tol=1e-10):
    """Policy iteration as in ex1_mdp.py: start with the uniform policy, evaluate it exactly, act greedily, repeat.

    A state keeps its action while that action is still greedy, so ties cannot make the loop cycle.
    Returns (V*, an optimal policy, the value table of each evaluated policy).
    """
    n_states = mdp["R"].shape[0]
    allowed = mdp["allowed"]
    policy = allowed / allowed.sum(axis=1, keepdims=True)
    tables, current = [], None
    for _ in range(1000):
        v = policy_value(mdp, policy, gamma)
        tables.append(v)
        q = q_table(mdp, v, gamma)
        best = q.argmax(axis=1)
        if current is not None:
            keep = q[np.arange(n_states), current] >= q.max(axis=1) - tol
            best = np.where(keep, current, best)
            if np.array_equal(best, current):
                return v, current, tables
        current = policy = best
    raise RuntimeError("policy iteration did not stop")


@app.function
def sup_norm(x):
    """The max norm: the largest absolute entry, max over s of |x(s)|."""
    return float(np.max(np.abs(x)))


@app.function
def sweeps_needed(e0, gamma, tol):
    """The smallest k with gamma^k e0 <= tol: k = ceil(ln(tol / e0) / ln(gamma)), and 0 when e0 <= tol."""
    if e0 <= tol:
        return 0
    return int(math.ceil(math.log(tol / e0) / math.log(gamma) - 1e-12))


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
    """The stop rule of ex1_mdp.py: the first k with max over s of |V_k(s) - V_{k-1}(s)| < theta. Returns (k, V_k)."""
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
    one-sweep ratio e_j / e_(j-1) (only while e_(j-1) > 1e-9, far above round-off), the sweeps that
    the bound needs to reach theta, the first sweep with e_j <= theta, and the stop of ex1_mdp.py.
    """
    mdp = recycling_robot()
    v_star, policy, _ = policy_iteration(mdp, gamma)
    tables = value_iteration(mdp, v0, gamma, n)
    errors = np.abs(tables - v_star).max(axis=1)
    bounds = errors[0] * gamma ** np.arange(n + 1)
    live = errors[:-1] > 1e-9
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
def greedy_run(slip, gamma, n, theta):
    """Value iteration on Cliff Walking from V_0 = 0, as in ex1_mdp.py, with the greedy policy after each sweep.

    A greedy action is wrong when its Q* value lies more than 1e-9 below the best one. Returns the
    tables, errors, wrong-action counts, the first sweep from which no action is wrong (None if some
    action is still wrong at sweep n), the stop of ex1_mdp.py with the wrong actions of its table,
    the errors of policy iteration after each evaluation, and the action gap Delta.
    """
    mdp = cliff_walking(slip)
    v_star, pi_star, pi_tables = policy_iteration(mdp, gamma)
    q_star = q_table(mdp, v_star, gamma)
    optimal = q_star >= q_star.max(axis=1, keepdims=True) - 1e-9
    zeros = np.zeros(len(v_star))
    tables = value_iteration(mdp, zeros, gamma, n)
    errors = np.abs(tables - v_star).max(axis=1)
    policies = np.array([greedy(mdp, v, gamma) for v in tables])
    rows = np.arange(len(v_star))
    wrong_cells = np.array([~optimal[rows, pi] & ~mdp["terminal"] for pi in policies])
    wrong = wrong_cells.sum(axis=1)
    bad = np.nonzero(wrong)[0]
    settled = None if wrong[-1] else (int(bad[-1]) + 1 if bad.size else 0)
    stop, v_stop = stop_sweep(mdp, zeros, gamma, theta)
    stop_wrong = int(np.sum(~optimal[rows, greedy(mdp, v_stop, gamma)] & ~mdp["terminal"]))
    gap = action_gap(q_star, mdp["terminal"])
    return {"mdp": mdp, "v_star": v_star, "pi_star": pi_star, "tables": tables, "errors": errors,
            "policies": policies, "wrong_cells": wrong_cells, "wrong": wrong, "settled": settled,
            "stop": stop, "stop_wrong": stop_wrong, "pi_errors": [sup_norm(t - v_star) for t in pi_tables],
            "gap": gap, "gap_sweeps": sweeps_needed(errors[0], gamma, gap / (2.0 * gamma)),
            "cells": int(np.sum(~mdp["terminal"]))}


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
    """A number as LaTeX for the live text: a decimal when 0.001 <= |x| < 10^5 (or 0), else m \\cdot 10^{e}."""
    x = float(x)
    if x == 0.0 or 1e-3 <= abs(x) < 1e5:
        text = f"{x:.{digits}g}"
        return text if "e" not in text else f"{x:.0f}"
    exp = math.floor(math.log10(abs(x)))
    return rf"{x / 10.0**exp:.{digits}g} \cdot 10^{{{exp}}}"


@app.function
def teach_back_case():
    """The numbers of the teach-back question: discount, start error and threshold."""
    return {"gamma": 0.9, "e0": 10.0, "theta": 1e-3}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does it mean that the Bellman backup T is a gamma-contraction in the max norm?",
         "For any two value tables U and V: max_s |TU(s) - TV(s)| <= gamma * max_s |U(s) - V(s)|. "
         "One sweep multiplies the largest gap by gamma or less."),
        ("Why does value iteration reach the same optimal table from every start table?",
         "V* is the only fixed point, V* = TV*. The error obeys ||V_k - V*|| <= gamma^k ||V_0 - V*||, and gamma^k goes to 0."),
        ("How many sweeps does the bound need to bring the error from e0 down to tol?",
         "k = ceil(ln(tol / e0) / ln(gamma)). For gamma near 1 this is about ln(e0 / tol) / (1 - gamma) sweeps."),
        ("ex1_mdp.py stops when one sweep changes no value by theta or more. How far from V* can the values still be?",
         "At most gamma * theta / (1 - gamma). With gamma = 0.9 and theta = 0.001 that is 0.009."),
        ("How do value iteration and policy iteration use pi(s) = argmax_a Q(s, a)?",
         "Value iteration uses it once, after the values converge. Policy iteration uses it in every round: "
         "evaluate the policy exactly, then act greedily. It stops when the greedy policy repeats."),
        ("Why is the greedy policy often optimal long before the values converge?",
         "The argmax needs only the order of the Q-values. Once ||V - V*|| < Delta / (2 gamma), "
         "with Delta the smallest action gap, no worse action can win."),
    ]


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
        best = brute_force_optimum(mdp, gamma)
        v_star, policy, _ = policy_iteration(mdp, gamma)
        assert np.allclose(v_star, best, atol=1e-10)
        assert np.allclose(policy_value(mdp, policy, gamma), best, atol=1e-10)
        sweeps = sweeps_needed(sup_norm(best), gamma, 1e-10)
        assert np.allclose(value_iteration(mdp, np.zeros(len(best)), gamma, sweeps)[-1], best, atol=1e-9)


@app.function
def test_errors_stay_below_the_bound():
    # V* comes from brute force here, not from the policy iteration inside contraction_run.
    mdp = recycling_robot()
    for gamma in (0.5, 0.9, 0.99):
        best = brute_force_optimum(mdp, gamma)
        for v0 in [(0.0, 0.0), (60.0, -60.0), (-60.0, 60.0), (5.0, 3.0)]:
            run = contraction_run(gamma, v0, 40, 1e-3)
            assert np.allclose(run["v_star"], best, atol=1e-10)
            errors = np.abs(run["tables"] - best).max(axis=1)
            assert np.all(errors <= errors[0] * gamma ** np.arange(41) * (1 + 1e-9) + 1e-12)
            assert run["max_ratio"] <= gamma + 1e-9
            assert run["first_below"] <= run["bound_sweeps"]
            far = value_iteration(mdp, v0, gamma, run["first_below"])
            assert sup_norm(far[-1] - best) <= 1e-3 < (sup_norm(far[-2] - best) if len(far) > 1 else 1.0)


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


@app.function
def test_greedy_policy_is_optimal_inside_the_gap():
    # If ||V - V*|| < Delta / (2 gamma), the greedy policy of V is optimal: its own value (a linear solve) is V*.
    rng = np.random.default_rng(11)
    for slip, gamma in [(0.1, 0.9), (0.2, 0.99), (0.0, 0.9)]:
        mdp = cliff_walking(slip)
        v_star, _, _ = policy_iteration(mdp, gamma)
        q_star = q_table(mdp, v_star, gamma)
        gap = action_gap(q_star, mdp["terminal"])
        loop = min(q_star[s].max() - q for s in range(len(v_star)) if not mdp["terminal"][s]
                   for q in q_star[s] if q < q_star[s].max() - 1e-9)
        assert abs(gap - loop) < 1e-12
        for _ in range(30):
            noise = rng.uniform(-1.0, 1.0, len(v_star))
            noise *= 0.99 * gap / (2.0 * gamma) / sup_norm(noise)
            pi = greedy(mdp, v_star + noise, gamma)
            assert np.allclose(policy_value(mdp, pi, gamma), v_star, atol=1e-8)


@app.function
def test_greedy_loss_stays_below_singh_yee():
    rng = np.random.default_rng(12)
    for mdp, gamma in [(cliff_walking(0.1), 0.9), (random_mdp(6, 5, 3), 0.95), (recycling_robot(), 0.9)]:
        v_star, _, _ = policy_iteration(mdp, gamma)
        for scale in (0.1, 1.0, 10.0):
            for _ in range(20):
                v = v_star + rng.uniform(-scale, scale, len(v_star))
                loss = sup_norm(v_star - policy_value(mdp, greedy(mdp, v, gamma), gamma))
                assert loss <= greedy_loss_bound(sup_norm(v - v_star), gamma) + 1e-9


@app.function
def test_wrong_actions_are_exactly_the_costly_ones():
    # A greedy policy with no wrong action has value V*; one wrong action makes it lose somewhere.
    c = cliff_settings()
    for slip in (0.0, 0.1, 0.3):
        run = greedy_run(slip, c["gamma"], 40, c["theta"])
        for k in range(41):
            loss = sup_norm(run["v_star"] - policy_value(run["mdp"], run["policies"][k], c["gamma"]))
            assert (loss > 1e-9) == (run["wrong"][k] > 0)
    # With gamma = 0.5 and no slip, the stop rule of ex1_mdp.py fires while its greedy policy still loses value.
    run = greedy_run(0.0, 0.5, 60, c["theta"])
    k, v = stop_sweep(run["mdp"], np.zeros(len(run["v_star"])), 0.5, c["theta"])
    loss = sup_norm(run["v_star"] - policy_value(run["mdp"], greedy(run["mdp"], v, 0.5), 0.5))
    assert run["stop"] == k < run["settled"] and run["stop_wrong"] > 0 and loss > 1e-6


@app.function
def test_sweeps_needed_matches_a_loop():
    rng = np.random.default_rng(13)
    for _ in range(300):
        e0, gamma, tol = 10 ** rng.uniform(-2, 3), rng.uniform(0.3, 0.995), 10 ** rng.uniform(-6, 1)
        k = 0
        while gamma**k * e0 > tol:
            k += 1
        assert sweeps_needed(e0, gamma, tol) == k
    case = teach_back_case()
    assert sweeps_needed(case["e0"], case["gamma"], case["theta"]) == 88  # the teach-back answer


@app.function
def test_policy_iteration_improves_every_round():
    for mdp, gamma in [(cliff_walking(0.1), 0.9), (cliff_walking(0.3), 0.99), (random_mdp(8, 6, 3), 0.9)]:
        v_star, _, tables = policy_iteration(mdp, gamma)
        for before, after in zip(tables[:-1], tables[1:]):
            assert np.all(after >= before - 1e-9)
        assert sup_norm(backup(mdp, v_star, gamma) - v_star) < 1e-9  # V* = T V*


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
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
    This notebook shows why both methods converge: each sweep multiplies the error by $\gamma$ or less.

    | Where this idea lives in the repository | File |
    |---|---|
    | Exercise 1: `PolicyIteration` and `ValueIteration` with open TODO blocks | [`reinforcement_learning/exercises/ex1_mdp.py`](../../reinforcement_learning/exercises/ex1_mdp.py) |
    | Cliff Walking: the model `P[s][a]` with a slip chance | [`reinforcement_learning/envs/grid_world.py`](../../reinforcement_learning/envs/grid_world.py) |
    | The run script: $\gamma = {_c["gamma"]}$, $\theta = {_c["theta"]}$ | [`reinforcement_learning/scripts/run_value_iteration.py`](../../reinforcement_learning/scripts/run_value_iteration.py) |
    | Exercise 1 in the lesson, with its teach-back questions | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md) |

    Notation: a value table $V$ holds one number per state $s$. The max norm $\lVert x \rVert_\infty = \max_s |x(s)|$ is the largest gap.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _p = robot_parameters()
    mo.md(rf"""
    ## 1. One sweep shrinks every gap by the factor $\gamma$

    Value iteration repeats one sweep, the Bellman backup $T$:

    $$(TV)(s) = \max_a \sum_{{s'}} P(s' \mid s,a)\,\big(r(s,a,s') + \gamma\,V(s')\big).$$

    Take any two tables $U$ and $V$. One sweep multiplies their largest gap by $\gamma$ or less:
    $\lVert TU - TV \rVert_\infty \le \gamma\,\lVert U - V \rVert_\infty$.
    The optimal table does not move, $V^* = TV^*$, so each sweep multiplies the distance to $V^*$ by $\gamma$ or less.
    Sources: Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd ed., section 4.4; Szepesvári, *Algorithms for Reinforcement Learning*, appendix A.

    The recycling robot of Sutton and Barto, example 3.3, has a high and a low battery state.
    Search earns {_p["r_search"]:g} and wait earns {_p["r_wait"]:g}; recharge, in the low state only, earns nothing.
    A search on a low battery fails with probability {1 - _p["beta"]:g}: a rescue costs {-_p["r_rescue"]:g} and recharges the robot.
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
                "k": {"value": 10, "min_value": 0, "max_value": 40, "step": 1, "digits": 0, "pixels_per_step": 4, "color": MODEL},
                "vh": {"value": 0, "min_value": -60, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
                "vl": {"value": 0, "min_value": -60, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "kk": "sweeps done so far",
                "g": "discount: weight of the next step",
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
    _k, _theta = int(round(_v["k"])), cliff_settings()["theta"]
    robot_run = contraction_run(_v["gamma"], (_v["vh"], _v["vl"]), 40, _theta)
    _old = contraction_run(_v0["gamma"], (_v0["vh"], _v0["vl"]), 40, _theta)
    _tables, _vs, _bounds = robot_run["tables"], robot_run["v_star"], robot_run["bounds"]
    # A square window around everything that the plane shows, so one unit has the same length on both axes.
    _pts = np.vstack([_tables, _old["tables"], [_vs - _bounds[0], _vs + _bounds[0], _old["v_star"]]])
    _lo, _hi = _pts.min(axis=0), _pts.max(axis=0)
    _mid, _half = (_lo + _hi) / 2.0, float(np.max(_hi - _lo)) / 2.0 * 1.06 + 0.5
    _squares = [{"x1": _vs[0] - b, "x2": _vs[0] + b, "y1": _vs[1] - b, "y2": _vs[1] + b} for b in _bounds[: _k + 1]]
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
            "before": [{"x": float(a), "y": float(b)} for a, b in _old["tables"]],
            "star": [{"x": float(_vs[0]), "y": float(_vs[1])}],
        },
        width=290,
        height=290,
    )
    _errs = [{"j": j, "e": float(e)} for j, e in enumerate(robot_run["errors"]) if e > 1e-12]
    _bound = [{"j": j, "b": float(b)} for j, b in enumerate(_bounds) if b > 1e-12]
    _before = [{"j": j, "e": float(e)} for j, e in enumerate(_old["errors"]) if e > 1e-12]
    _ydom, _yticks = decade_ticks([_theta] + [r["e"] for r in _errs + _before] + [r["b"] for r in _bound])
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width: 390, height: 290, marginLeft: 50, marginTop: 30, marginBottom: 32,
            x: { domain: [0, 40], label: "sweep j →" },
            y: { type: "log", domain: ydom, ticks: yticks, grid: true, label: "↑ error ‖V_j − V*‖∞",
                 tickFormat: (d) => { const e = Math.round(Math.log10(d)); return e === 0 ? "1" : e === 1 ? "10" : "10" + String(e).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]); } },
            marks: [
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeWidth: 1.5, strokeOpacity: 0.8 }),
                Plot.ruleY([theta], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.text([theta], { x: 0, y: (d) => d, text: () => "θ", dx: 5, dy: -8, textAnchor: "start", fill: "#444444" }),
                Plot.line(bound, { x: "j", y: "b", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(before, { x: "j", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot(errs, { x: "j", y: "e", fill: "#b45b1b", r: 2.5 }),
            ],
        })
        """,
        variables={"k": _k, "theta": _theta, "ydom": _ydom, "yticks": _yticks, "bound": _bound, "errs": _errs, "before": _before},
        width=390,
        height=290,
    )
    _e, _b = robot_run["errors"][_k], _bounds[_k]
    _at_k = rf"$e_k = {tex_num(_e)} \le {tex_num(_b)}$" if _b > 1e-12 else r"both $e_k$ and its bound are below $10^{-12}$, the round-off level"
    mo.vstack(
        [
            shrink,
            mo.hstack([plane_plot, error_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: blue dots are the tables $V_j$, the black dot is $V^* = ({_vs[0]:.2f}, {_vs[1]:.2f})$.
                Purple squares hold all tables within $\gamma^j e_0$ of $V^*$, with $e_0 = {_bounds[0]:.2f}$; the bold one belongs to $k = {_k}$.
                Right: the error $e_j$ (orange) under the bound $\gamma^j e_0$ (purple). At sweep $k$: {_at_k}.
                Dashed gray: the run before your last drag.
                """
            ),
        ],
        gap=0.5,
    )
    return (robot_run,)


@app.cell(hide_code=True)
def _(mo, robot_run, shrink):
    _g, _theta = shrink.values["gamma"], cliff_settings()["theta"]
    mo.md(rf"""
    **Analogy.** A copier shrinks each copy to $\gamma$ of its size. Copy the copy again and again.
    Any start picture ends as the same dot. The Bellman backup is such a copier for value tables, and $V^*$ is the dot.

    **Do.** Predict first, then drag to check:

    1. Drag $\gamma$ from 0.90 to 0.99. Does the bound need two times or ten times more sweeps?
    2. Move $V_0$ far away, for example to $(60, -60)$. Does the black dot $V^*$ move?
    3. Can one sweep ever raise the error? Watch the largest one-sweep ratio below.

    **Observe.** The largest one-sweep ratio $e_j / e_{{j-1}}$ is ${robot_run["max_ratio"]:.3f}$, never above $\gamma = {_g:.2f}$.
    To reach $\theta = {_theta}$, the bound needs {robot_run["bound_sweeps"]} sweeps, and the real run needs {robot_run["first_below"]}.
    The stop rule of `ex1_mdp.py` fires at sweep {robot_run["stop"]}.
    There the error is ${tex_num(robot_run["stop_error"])}$, below $\gamma\theta/(1-\gamma) = {tex_num(robot_run["stop_bound"])}$.
    The best action in the low state is {["search", "wait", "recharge"][int(robot_run["policy"][1])]}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _c = cliff_settings()
    mo.md(rf"""
    ## 2. Act greedily: $\pi(s) = \arg\max_a Q(s, a)$

    A value table becomes a policy through one rule: score every action, then pick the best.

    $$Q(s,a) = \sum_{{s'}} P(s' \mid s,a)\,\big(r + \gamma\,V(s')\big), \qquad \pi(s) = \arg\max_a Q(s,a).$$

    Value iteration applies the rule once, at the end. Policy iteration applies it in every round, after an exact evaluation.
    The rule needs only the order of the Q-values, not their exact size.
    Sources: Sutton and Barto, sections 4.2 and 4.3 and example 6.6; Singh and Yee (1994) for the loss bound.

    The grid is Cliff Walking from exercise 1: {_c["nrow"]} by {_c["ncol"]} cells with a cliff along the bottom edge.
    A step costs {-_c["step"]:g}. A fall costs {-_c["fall"]:g} and ends the episode, as the goal $G$ does.
    With the chance "slip", a move goes in one of the other three directions. Value iteration starts from $V_0 = 0$, as in `ex1_mdp.py`.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    act = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"Q_k(s,a) &= \textstyle\sum_{s'} P(s' \mid s,a)\,\big(r + {\note{g}{\tangle{gamma}}}\,V_k(s')\big) \\"
                r"\pi_k(s) &= \arg\max_a Q_k(s,a),\quad k = \note{kk}{\tangle{k}},\ \ \text{slip} = \note{sl}{\tangle{slip}}"
                r"\end{aligned}"
            ),
            parameters={
                "gamma": {"value": 0.9, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
                "k": {"value": 6, "min_value": 0, "max_value": 60, "step": 1, "digits": 0, "pixels_per_step": 4, "color": MODEL},
                "slip": {"value": 0.1, "min_value": 0.0, "max_value": 0.3, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "g": "discount: weight of the next step",
                "kk": "sweeps of value iteration so far",
                "sl": "chance that a move goes another way",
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
    _old = greedy_run(_v0["slip"], _v0["gamma"], 60, _c["theta"])
    _mdp, _vk = cliff_run["mdp"], cliff_run["tables"][_k]
    _pi, _bad = cliff_run["policies"][_k], cliff_run["wrong_cells"][_k]
    _ncol = _mdp["ncol"]
    _route = route(_mdp, _pi)
    _low = float(np.min(cliff_run["v_star"][~_mdp["terminal"]]))
    _glyph = ["↑", "↓", "←", "→"]
    _cells, _ok, _wrong, _boxes = [], [], [], []
    for _s in range(len(_vk)):
        _row, _col = divmod(_s, _ncol)
        _box = {"x1": _col - 0.5, "x2": _col + 0.5, "y1": _row - 0.5, "y2": _row + 0.5}
        if _mdp["terminal"][_s]:
            continue
        # Darker blue: a higher value V_k(s). V_0 = 0 is the top of the scale, the lowest V* its bottom.
        _cells.append({**_box, "op": 0.06 + 0.4 * (float(_vk[_s]) - _low) / (0.0 - _low)})
        if _bad[_s]:
            _boxes.append(_box)
        if _s not in _route:
            (_wrong if _bad[_s] else _ok).append({"x": _col, "y": _row, "t": _glyph[int(_pi[_s])]})
    _steps = [{"x1": a % _ncol, "y1": a // _ncol, "x2": b % _ncol, "y2": b // _ncol} for a, b in zip(_route[:-1], _route[1:])]
    _old_route = route(_old["mdp"], _old["policies"][int(round(_v0["k"]))])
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
                Plot.rect(boxes, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#b45b1b", strokeWidth: 2.5, inset: 3 }),
                Plot.text(ok, { x: "x", y: "y", text: "t", fontSize: 18, fill: "#444444" }),
                Plot.text(wrong, { x: "x", y: "y", text: "t", fontSize: 18, fontWeight: "bold", fill: "#b45b1b" }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.arrow(steps, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 3, headLength: 9, insetEnd: 4 }),
                Plot.text([0], { x: 5.5, y: 3, text: () => "cliff", fill: "white", fontSize: 13 }),
                Plot.text([0], { x: 11, y: 3, text: () => "G", fill: "white", fontSize: 15, fontWeight: "bold" }),
                Plot.text([0], { x: -0.3, y: 3.3, text: () => "S", fill: "#246bce", fontSize: 12, fontWeight: "bold" }),
            ],
        })
        """,
        variables={
            "cells": _cells,
            "boxes": _boxes,
            "ok": _ok,
            "wrong": _wrong,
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
                Plot.line(pi, { x: "j", y: "e", stroke: "#444444" }),
                Plot.dot(pi, { x: "j", y: "e", symbol: "square", fill: "#444444", r: 3.5 }),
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
            y: { grid: true, label: "↑ wrong greedy actions" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeWidth: 1.5, strokeOpacity: 0.8 }),
                Plot.line(before, { x: "j", y: "w", stroke: "#888888", strokeDasharray: "4,4", curve: "step-after" }),
                Plot.line(rows, { x: "j", y: "w", stroke: "#b45b1b", strokeWidth: 2, curve: "step-after" }),
            ],
        })
        """,
        variables={
            "n": _n,
            "k": _k,
            "rows": [{"j": j, "w": int(w)} for j, w in enumerate(cliff_run["wrong"])],
            "before": [{"j": j, "w": int(w)} for j, w in enumerate(_old["wrong"])],
        },
        width=320,
        height=185,
    )
    mo.vstack(
        [
            act,
            grid_plot,
            mo.hstack([error_curves, wrong_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Grid: darker blue is a higher $V_k(s)$, and blue arrows trace $\pi_k$ from $S$ without slips. Orange marks a wrong greedy action.
                Left: the error of value iteration per sweep (orange), its bound $\gamma^k e_0$ (purple), and policy iteration per evaluation (gray).
                Policy iteration hits $V^*$ exactly at evaluation {len(cliff_run["pi_errors"])}. Right: wrong greedy actions per sweep. Dashed gray: before your last drag.
                """
            ),
        ],
        gap=0.5,
    )
    return (cliff_run,)


@app.cell(hide_code=True)
def _(act, cliff_run, mo):
    _k, _g = int(round(act.values["k"])), act.values["gamma"]
    _e = float(cliff_run["errors"][_k])
    _loss = sup_norm(cliff_run["v_star"] - policy_value(cliff_run["mdp"], cliff_run["policies"][_k], _g))
    _last = len(cliff_run["errors"]) - 1
    _settled = (
        f"Every greedy action is optimal from sweep {cliff_run['settled']} on."
        if cliff_run["settled"] is not None
        else f"Some greedy action is still wrong at sweep {_last}."
    )
    _early = (
        f" At that stop, {cliff_run['stop_wrong']} greedy {'action is' if cliff_run['stop_wrong'] == 1 else 'actions are'} still wrong."
        if cliff_run["stop_wrong"]
        else ""
    )
    _verb = "is" if cliff_run["wrong"][_k] == 1 else "are"
    mo.md(rf"""
    **Analogy.** To find the tallest of three friends, you need no exact heights.
    A rough tape is enough while its error stays below half the height gap. The greedy rule needs only the order of the Q-values.

    **Do.** Predict first, then drag to check:

    1. At which sweep $k$ does the last orange arrow disappear? Drag $k$ upward from 0.
    2. Drag $k$ to 40. Set slip to 0.00, then to 0.20. Does the blue route stay on the cliff edge?
    3. Set slip to 0.00 and $\gamma$ to 0.50. Does the stop rule fire before every arrow is right?

    **Observe.** After $k = {_k}$ sweeps, {cliff_run["wrong"][_k]} of {cliff_run["cells"]} greedy actions {_verb} wrong, and $\lVert V_k - V^* \rVert_\infty = {tex_num(_e)}$.
    {_settled} The stop rule of `ex1_mdp.py` fires at sweep {cliff_run["stop"]}.{_early}
    Policy iteration needs {len(cliff_run["pi_errors"])} evaluations.
    In its worst state, the greedy policy of $V_k$ loses ${tex_num(_loss)}$ against $V^*$.
    Singh and Yee guarantee at most $2\gamma\varepsilon_k/(1-\gamma) = {tex_num(greedy_loss_bound(_e, _g))}$.
    The action gap is $\Delta = {tex_num(cliff_run["gap"], 2)}$, so the second derivation guarantees optimal actions from sweep {cliff_run["gap_sweeps"]} on.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _c = cliff_settings()
    mo.accordion(
        {
            "Derivation: the contraction, and what the stop rule of ex1_mdp.py guarantees": mo.vstack([mo.md(r"""
            #### One sweep shrinks every gap by $\gamma$

            Fix one state $s$. Let $a_1$ be the best action for $U$. Then
            $(TU)(s) - (TV)(s) \le Q_U(s,a_1) - Q_V(s,a_1)$, because $(TV)(s) \ge Q_V(s,a_1)$.
            Swap $U$ and $V$ for the other sign. Both action values share the reward, so it cancels:

            $$|(TU)(s) - (TV)(s)| \le \max_a \gamma \sum_{s'} P(s' \mid s,a)\,|U(s') - V(s')| \le \gamma\,\lVert U - V \rVert_\infty.$$

            The last step holds because the weights $P(s' \mid s,a)$ are positive and add up to one.
            Take the largest left side over all states: $\lVert TU - TV \rVert_\infty \le \gamma\,\lVert U - V \rVert_\infty$.
            Now put $U = V_{k-1}$ and $V = V^*$, and use $V^* = TV^*$:

            $$\lVert V_k - V^* \rVert_\infty \le \gamma\,\lVert V_{k-1} - V^* \rVert_\infty \le \dots \le \gamma^k\,\lVert V_0 - V^* \rVert_\infty.$$

            Banach's fixed-point theorem adds that $V^*$ exists and is unique.
            A shift by a constant $c$ gives $T(V + c) = TV + \gamma c$, so no better factor than $\gamma$ holds in general.
            The tests `test_backup_is_a_gamma_contraction` and `test_errors_stay_below_the_bound` check both lines.
            """), mo.md(rf"""
            #### The stop rule of `ex1_mdp.py`

            The exercise stops when one sweep changes no value by $\theta$ or more.
            Use the contraction once, then the triangle inequality:

            $$\lVert V_{{k+1}} - V^* \rVert_\infty \le \gamma\,\lVert V_k - V^* \rVert_\infty \le \gamma\,\big(\lVert V_k - V_{{k+1}} \rVert_\infty + \lVert V_{{k+1}} - V^* \rVert_\infty\big).$$

            Move the last term to the left: $\lVert V_{{k+1}} - V^* \rVert_\infty \le \frac{{\gamma}}{{1-\gamma}}\,\lVert V_{{k+1}} - V_k \rVert_\infty$.
            With $\gamma = {_c["gamma"]}$ and $\theta = {_c["theta"]}$, the error at the stop is at most ${stop_rule_error(_c["theta"], _c["gamma"]):.3f}$.
            A small last step does not mean a small error when $\gamma$ is close to one.
            Puterman, *Markov Decision Processes*, section 6.3, uses this rule. The test `test_stop_rule_bound` checks it on three tasks.
            """)]),
            "Derivation: greedy policies, and why policy iteration stops at V*": mo.vstack([mo.md(r"""
            #### The greedy policy is right before the values are

            Write $\varepsilon = \lVert V - V^* \rVert_\infty$. The action values of $V$ and $V^*$ differ by at most $\gamma\varepsilon$:

            $$|Q_V(s,a) - Q^*(s,a)| \le \gamma \sum_{s'} P(s' \mid s,a)\,|V(s') - V^*(s')| \le \gamma\varepsilon.$$

            Let $\Delta$ be the smallest gap between the best action and a worse one.
            A worse action $b$ beats a best action $a^*$ only if $Q^*(s,a^*) - \gamma\varepsilon \le Q^*(s,b) + \gamma\varepsilon$.
            That needs $\Delta \le 2\gamma\varepsilon$. So for $\varepsilon < \Delta/(2\gamma)$ every greedy action is optimal.
            Without a gap, Singh and Yee (1994) still bound the loss: $V^*(s) - V^{\pi}(s) \le 2\gamma\varepsilon/(1-\gamma)$.
            The tests `test_greedy_policy_is_optimal_inside_the_gap` and `test_greedy_loss_stays_below_singh_yee` check both bounds.
            """), mo.md(r"""
            #### Policy iteration stops at $V^*$

            Let $\pi'$ be greedy for $V^\pi$. The best action is at least as good as the average over $\pi$:
            $Q^\pi(s, \pi'(s)) \ge V^\pi(s)$ in every state.
            Follow $\pi'$ for one step and $\pi$ after that, then repeat the argument one step later.
            This is the policy improvement theorem: $V^{\pi'} \ge V^\pi$ (Sutton and Barto, section 4.2).
            A state changes its action only for a strictly better one, so its value rises and no policy comes back.
            A finite task has finitely many deterministic policies, so the loop stops.
            At the stop, $\pi$ is greedy for its own values: $V^\pi = TV^\pi$. The fixed point is unique, so $V^\pi = V^*$.
            The tests `test_policy_iteration_improves_every_round` and `test_policy_iteration_matches_brute_force` check this.
            """)]),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _t = teach_back_case()
    _ratio = math.log(_t["theta"] / _t["e0"]) / math.log(_t["gamma"])
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** Value iteration runs with $\gamma = {_t["gamma"]}$, and $V_0$ starts ${_t["e0"]:g}$ away from $V^*$.
            How many sweeps does the bound need to reach $\theta = {_t["theta"]}$?
            Why can the greedy policy be optimal much earlier? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"""
                        The bound needs $\gamma^k \cdot {_t["e0"]:g} \le {_t["theta"]}$, so $k \ge \ln({_t["theta"]}/{_t["e0"]:g}) / \ln {_t["gamma"]} = {_ratio:.2f}$.
                        That gives {sweeps_needed(_t["e0"], _t["gamma"], _t["theta"])} sweeps.
                        The greedy policy needs only the order of the Q-values.
                        Once $\lVert V_k - V^* \rVert_\infty < \Delta/(2\gamma)$, no worse action can overtake the best one.
                        """
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and both derivations.
            Then read Sutton and Barto, sections 4.3 and 4.4, and fill the TODO blocks of `ex1_mdp.py`.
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
