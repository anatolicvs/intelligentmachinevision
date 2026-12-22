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
def edge_cell(reward, gamma, p, v_east, v_cliff, v_north):
    """One Bellman backup at a cell on the cliff edge, with two moves.

    east: lands on the east cell (value v_east) with probability p, else slips into the cliff (value v_cliff).
    north: lands on the north cell (value v_north) for sure.
    Q(a) = R(s) + gamma * sum_s' P(s' | s, a) V(s'), and V(s) = max_a Q(a).
    best is "either way" when the two moves tie: always for gamma = 0, and at p = p* for gamma > 0.
    """
    e_east = p * v_east + (1.0 - p) * v_cliff
    q_east = reward + gamma * e_east
    q_north = reward + gamma * v_north
    if abs(q_east - q_north) <= 1e-12 * max(1.0, abs(q_east)):
        best = "either way"
    elif q_east > q_north:
        best = "east"
    else:
        best = "north"
    return {"e_east": e_east, "q_east": q_east, "q_north": q_north, "v": max(q_east, q_north), "best": best}


@app.function
def switch_point(v_east, v_cliff, v_north):
    """The chance p* at which east and north tie: (v_north - v_cliff) / (v_east - v_cliff).

    R(s) and gamma > 0 drop out. The widget keeps v_east > v_cliff, so the division is safe,
    and east wins for p > p*.
    """
    return (v_north - v_cliff) / (v_east - v_cliff)


@app.function
def horizon(gamma):
    """Effective horizon of a discount: 1 / (1 - gamma), the sum of gamma^t over t = 0, 1, 2, ... (gamma < 1)."""
    return 1.0 / (1.0 - gamma)


@app.function
def discount_weights(gamma, n):
    """The weights gamma^t of the steps t = 0 ... n - 1."""
    return float(gamma) ** np.arange(n, dtype=float)


@app.function
def share_of_first_steps(gamma, n):
    """The share of the total weight that the steps t = 0 ... n - 1 carry: 1 - gamma^n."""
    return 1.0 - gamma**n


@app.function
def steps_for_share(gamma, share):
    """The smallest n whose first n steps carry at least `share` of the total weight (0 < gamma < 1)."""
    return max(1, math.ceil(math.log(1.0 - share) / math.log(gamma) - 1e-9))


@app.function
def weight_at_horizon(gamma):
    """The weight gamma^H of a reward at the horizon H = 1 / (1 - gamma).

    For 0 < gamma < 1, ln(gamma) / (1 - gamma) < -1, so the weight stays below 1/e. It tends to 1/e as gamma -> 1.
    """
    return gamma ** horizon(gamma)


@app.function
def path_value(step, gamma, moves):
    """Value of a cell `moves` sure moves from the goal, when every cell on the way pays `step`, the goal too.

    The robot pays at t = 0 ... moves, so moves + 1 times: V = step * (1 - gamma^(moves + 1)) / (1 - gamma).
    """
    return step * (1.0 - gamma ** (moves + 1)) / (1.0 - gamma)


@app.function
def skill_example():
    """A generic skill for the text of section 2: control step (s), discount of one control step, skill length (s)."""
    return {"dt": 0.02, "gamma": 0.99, "seconds": 3.0}


@app.function
def option_value(rewards, gamma, v_next):
    """Value of a skill (an option) that pays `rewards` at its k control steps, then hands over to a state worth v_next.

    Q(s, o) = sum_{t<k} gamma^t r_t + gamma^k V(s'): the Bellman equation of a semi-Markov decision process.
    """
    r = np.asarray(rewards, dtype=float)
    return float(np.sum(discount_weights(gamma, r.size) * r) + gamma ** r.size * v_next)


@app.function
def mean_discount(gamma, durations, probs):
    """E[gamma^K] for a skill whose length K takes the values `durations` with the chances `probs`."""
    k, p = np.asarray(durations, dtype=float), np.asarray(probs, dtype=float)
    return float(np.sum(p * gamma**k))


@app.function
def retry_discount(gamma, k, p):
    """E[gamma^(k N)] for a skill of k steps that succeeds with the chance p and repeats until it succeeds.

    N is geometric: P(N = j) = (1 - p)^(j - 1) p. The geometric series gives p gamma^k / (1 - (1 - p) gamma^k).
    """
    g = gamma**k
    return p * g / (1.0 - (1.0 - p) * g)


@app.function
def cliff_world(slip, step=-1.0, cliff=-100.0, n_rows=4, n_cols=12):
    """Cliff Walking of Sutton and Barto (2018), example 6.6, changed as in grid_world.py, in the R(s) form.

    Layout and slip rule as in reinforcement_learning/envs/grid_world.py: start bottom left, goal bottom
    right, cliff between them. Moves 0 up, 1 down, 2 left, 3 right. The intended move happens with
    probability 1 - slip, each other move with slip / 3. A move into the border keeps the cell.
    Each free cell and the goal pay `step`; a cliff cell pays `cliff`. Goal and cliff cells end the
    episode, so there V = R. (In the book a fall sends the robot back to the start, and no move slips.)
    """
    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))
    n = n_rows * n_cols
    start, goal = (n_rows - 1) * n_cols, n - 1
    cliff_cells = np.arange(start + 1, goal)
    terminal = np.zeros(n, dtype=bool)
    terminal[cliff_cells] = True
    terminal[goal] = True
    reward = np.full(n, float(step))
    reward[cliff_cells] = float(cliff)
    p = np.zeros((n, 4, n))
    for s in range(n):
        if terminal[s]:
            p[s, :, s] = 1.0
            continue
        row, col = divmod(s, n_cols)
        for b, (d_row, d_col) in enumerate(moves):
            nxt = min(n_rows - 1, max(0, row + d_row)) * n_cols + min(n_cols - 1, max(0, col + d_col))
            for a in range(4):
                p[s, a, nxt] += (1.0 - slip) if a == b else slip / 3.0
    return {"p": p, "reward": reward, "terminal": terminal, "start": start, "goal": goal,
            "cliff": cliff_cells, "n_rows": n_rows, "n_cols": n_cols, "moves": moves}


@app.function
def bellman_backup(v, reward, gamma, p, terminal):
    """One sweep of V(s) <- R(s) + gamma * max_a sum_s' P(s' | s, a) V(s') over all cells.

    p has the shape (states, moves, states). Terminal cells keep V = R.
    Returns (new values, Q) with Q[s, a] = R(s) + gamma * sum_s' P(s' | s, a) V(s').
    """
    q = reward[:, None] + gamma * (p @ v)
    return np.where(terminal, reward, q.max(axis=1)), q


@app.function
def value_iteration(p, reward, terminal, gamma, track=0, tol=1e-10, max_sweeps=5000):
    """Start at V = 0 and repeat bellman_backup until no value changes by more than tol.

    Returns the values, Q, the number of sweeps, the value of cell `track` after each sweep,
    and the Bellman residual max_s |backup(V)(s) - V(s)| of the result.
    """
    v = np.zeros(len(reward))
    history, sweeps = [], 0
    for sweeps in range(1, max_sweeps + 1):
        new, _ = bellman_backup(v, reward, gamma, p, terminal)
        change = float(np.max(np.abs(new - v)))
        v = new
        history.append(float(v[track]))
        if change <= tol:
            break
    check, q = bellman_backup(v, reward, gamma, p, terminal)
    return {"v": v, "q": q, "sweeps": sweeps, "history": np.array(history),
            "residual": float(np.max(np.abs(check - v)))}


@app.function
def greedy_policy(q, terminal, tol=1e-9):
    """Best move of each cell: the first one among near ties. -1 in terminal cells."""
    best = q.max(axis=1, keepdims=True)
    return np.where(terminal, -1, np.argmax(q >= best - tol, axis=1))


@app.function
def policy_values(p, reward, terminal, gamma, pi):
    """Exact values of a fixed policy pi: solve (I - gamma P_pi) V = R on the free cells.

    Terminal cells keep V = R. This is a linear solve, independent of value iteration.
    """
    n = len(reward)
    free = ~terminal
    p_pi = p[np.arange(n), np.where(terminal, 0, pi)]
    lhs = np.eye(int(free.sum())) - gamma * p_pi[np.ix_(free, free)]
    rhs = reward[free] + gamma * p_pi[np.ix_(free, terminal)] @ reward[terminal]
    v = reward.astype(float).copy()
    v[free] = np.linalg.solve(lhs, rhs)
    return v


@app.function
def planned_path(world, pi):
    """Follow the best move from the start with no slip.

    Returns (cells, end): end is "goal", "cliff", or "loop" when the path returns to a cell it visited.
    A move into the border repeats the last cell, so it also ends as a "loop".
    """
    n_rows, n_cols, moves = world["n_rows"], world["n_cols"], world["moves"]
    s = world["start"]
    cells, seen = [s], {s}
    while True:
        if s == world["goal"]:
            return cells, "goal"
        if world["terminal"][s]:
            return cells, "cliff"
        row, col = divmod(s, n_cols)
        d_row, d_col = moves[int(pi[s])]
        s = min(n_rows - 1, max(0, row + d_row)) * n_cols + min(n_cols - 1, max(0, col + d_col))
        cells.append(s)
        if s in seen:
            return cells, "loop"
        seen.add(s)


@app.function
def value_iteration_reward_on_move(world, gamma, tol=1e-12, max_sweeps=10000, v0=None):
    """Value iteration in the form of reinforcement_learning/exercises/ex1_mdp.py.

    The reward r(s') comes with the move into s', and a move into a terminal cell ends the sum:
    Q_ex(s, a) = sum_s' P(s' | s, a) (r(s') + gamma * V_ex(s') * [s' is free]). Terminal cells keep V_ex = 0.
    v0 is the start of the iteration (default 0). For gamma < 1 every start reaches the same V_ex.
    Returns (V_ex, Q_ex).
    """
    p, r, terminal = world["p"], world["reward"], world["terminal"]
    go_on = np.where(terminal, 0.0, 1.0)
    v = np.zeros(len(r)) if v0 is None else np.array(v0, dtype=float)
    for _ in range(max_sweeps):
        new = np.where(terminal, 0.0, (p @ (r + gamma * go_on * v)).max(axis=1))
        done = float(np.max(np.abs(new - v))) <= tol
        v = new
        if done:
            break
    return v, p @ (r + gamma * go_on * v)


@app.function
def solve_cliff_world(gamma, rfree, cliff, slip, _cache={}):
    """Value iteration, best moves and planned path of the cliff world for one state of the widget.

    Also the values V_ex of the form of ex1_mdp.py, with the reward on the move.
    The results stay in a small cache, so the state before a drag costs nothing while you drag.
    Treat the returned arrays as read-only.
    """
    key = tuple(round(float(x), 9) for x in (gamma, rfree, cliff, slip))
    if key not in _cache:
        if len(_cache) > 64:
            _cache.clear()
        world = cliff_world(slip, rfree, cliff)
        run = value_iteration(world["p"], world["reward"], world["terminal"], gamma, track=world["start"])
        policy = greedy_policy(run["q"], world["terminal"])
        path, end = planned_path(world, policy)
        # Warm start at (V - R) / gamma keeps a drag fast. The iteration still finds V_ex by itself.
        guess = np.where(world["terminal"], 0.0, (run["v"] - world["reward"]) / gamma) if gamma > 0 else None
        v_ex, _ = value_iteration_reward_on_move(world, gamma, tol=1e-10, v0=guess)
        _cache[key] = {"world": world, "run": run, "policy": policy, "path": path, "end": end, "v_ex": v_ex}
    return _cache[key]


@app.function
def fewest_moves(world):
    """Fewest sure moves from the start to the goal around the cliff: a breadth-first search."""
    n_rows, n_cols, goal = world["n_rows"], world["n_cols"], world["goal"]
    dist, frontier = {world["start"]: 0}, [world["start"]]
    while frontier:
        nxt = []
        for s in frontier:
            if s == goal:
                return dist[s]
            row, col = divmod(s, n_cols)
            for d_row, d_col in world["moves"]:
                r2, c2 = row + d_row, col + d_col
                if 0 <= r2 < n_rows and 0 <= c2 < n_cols:
                    s2 = r2 * n_cols + c2
                    if s2 not in dist and (s2 == goal or not world["terminal"][s2]):
                        dist[s2] = dist[s] + 1
                        nxt.append(s2)
        frontier = nxt
    return None


@app.function
def free_rows_to_cliff(world, path):
    """Free rows between a path that reaches the goal and the cliff, over the columns above the cliff."""
    n_rows, n_cols = world["n_rows"], world["n_cols"]
    lowest = max(c // n_cols for c in path if 1 <= c % n_cols <= n_cols - 2)
    return n_rows - 2 - lowest


@app.function
def edge_walk_value(gamma, rfree, cliff, slip):
    """V(start) when the robot plays the best policy of slip 0 at this slip.

    With the default rewards that policy walks along the cliff edge. policy_values solves its linear
    equations, so the number is exact. The best policy at this slip is worth at least as much.
    """
    calm = solve_cliff_world(gamma, rfree, cliff, 0.0)
    world = solve_cliff_world(gamma, rfree, cliff, slip)["world"]
    return float(policy_values(world["p"], world["reward"], world["terminal"], gamma, calm["policy"])[world["start"]])


@app.function
def aima_4x3_world(step=-0.04):
    """The 4 x 3 world of Russell and Norvig (AIMA 3rd ed., section 17.1) in the R(s) form.

    Row 0 is the top row. A wall stands at row 1, column 1. Terminal cells: +1 at (0, 3), -1 at (1, 3).
    The intended move happens with probability 0.8, each right-angle move with 0.1. A bump keeps the cell.
    Returns (p, reward, terminal, index) where index maps (row, col) to the state number.
    """
    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))
    right_angles = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}
    wall = (1, 1)
    index = {}
    for row in range(3):
        for col in range(4):
            if (row, col) != wall:
                index[(row, col)] = len(index)
    n = len(index)
    terminal = np.zeros(n, dtype=bool)
    reward = np.full(n, float(step))
    for cell, value in (((0, 3), 1.0), ((1, 3), -1.0)):
        terminal[index[cell]] = True
        reward[index[cell]] = value
    p = np.zeros((n, 4, n))
    for (row, col), s in index.items():
        if terminal[s]:
            p[s, :, s] = 1.0
            continue
        for a in range(4):
            for b, prob in ((a, 0.8), (right_angles[a][0], 0.1), (right_angles[a][1], 0.1)):
                r2, c2 = row + moves[b][0], col + moves[b][1]
                if (r2, c2) not in index:
                    r2, c2 = row, col
                p[s, a, index[(r2, c2)]] += prob
    return p, reward, terminal, index


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the Bellman equation of this notebook and name each part.",
         "V(s) = R(s) + γ $\\max_{a}$ $\\Sigma_{s}$' P(s'|s,a) V(s') in every free cell. The parts: the reward now, the discount, "
         "the best move, the chance of each next cell, its value. In a goal or cliff cell, V(s) = R(s)."),
        ("At one cell, with fixed neighbor values, why do R(s) and γ > 0 not change the best move?",
         "R(s) adds the same amount to every move, and γ scales every move by the same factor. "
         "Only $\\Sigma_{s}$' P(s'|s,a) V(s') decides. In a full grid, γ and R also change V(s'), so the best move can change."),
        ("What is the horizon of a discount γ < 1, and what is a reward r at every step worth?",
         f"About 1/(1-γ) steps, because the weights γ^t sum to 1/(1-γ). For γ = 0.9 it is {horizon(0.9):.0f} steps. "
         "A reward r at every step, forever, is worth r/(1-γ): the reward times the horizon."),
        ("What does Markov mean in a Markov decision process, and where does the Bellman equation use it?",
         "The next cell depends only on the current cell and the move, not on the earlier path. "
         "So the best plan from the next cell s' is the same problem again, worth V(s')."),
        ("Why does a slip chance push the planned path away from the cliff?",
         "Each step next to the cliff risks a fall worth $R_{\\mathrm{cliff}}$. The max of the Bellman equation "
         "trades a longer path for less risk."),
        ("An agent calls a skill that runs k control steps. How does the Bellman equation discount the value after it?",
         "With $\\gamma^{k}$: Q(s, o) = E[$\\sum_{t<k}$ $\\gamma^{t}$ $r_{t}$ + $\\gamma^{k}$ V(s')], an option in a semi-Markov decision process. "
         "For a random length K use E[$\\gamma^{K}$]. It is larger than $\\gamma^{E}$[K], because $\\gamma^{k}$ is convex in k."),
        ("ex1_mdp.py puts the reward on the move. Does its policy differ from the R(s) form?",
         "Not for γ > 0. Q(s,a) of the R(s) form equals R(s) + γ $Q_{\\mathrm{ex}}$(s,a): the same order of moves, the same policy. "
         "At γ = 0 the R(s) form ties all moves, but $Q_{\\mathrm{ex}}$ still avoids the cliff."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Value: best expected discounted sum",
         "The value $V(s)$ of a cell is the best expected discounted sum of rewards from that cell on."),
        ("T2", "Markov: only the present counts",
         "In a Markov decision process, the chances of the next cell depend only on the current cell and the move."),
        ("T3", "Expected value: outcomes times chances",
         "The expected value of a random outcome is the sum of each outcome times its chance."),
        ("T4", "Shift or stretch keeps the best",
         "Adding one number to every option, or multiplying every option by one positive number, keeps the same option on top."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "One cell looks one step ahead", ["T1", "T2", "T3"]),
        ("S", "Switch point ignores reward and discount", ["B", "T4"]),
        ("H", "Discount weights sum to the horizon", ["T1"]),
        ("F", "Value iteration finds the fixed point", ["B", "H"]),
        ("G", "Safe path trades length for risk", ["F", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A move lands on a cell worth 10 with chance 0.8, else on a cell worth -100. "
                    "What is the expected value of the next cell?",
         "-12", ["-45", "8", "10"],
         r"Weigh each outcome by its chance: $0.8 \cdot 10 + 0.2 \cdot (-100) = 8 - 20 = -12$. "
         "The answer -45 averages the two values and ignores the chances. The answer 8 drops the rare outcome. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "In P(s' | s, a) = 0.7, what does 0.7 give?",
         "The chance to land in s' after move a in s",
         ["The chance to be in s before a move into s'", "The chance to pick move a in cell s"],
         "The bar reads 'given': the chance of s', given the cell s and the move a. "
         "The second option swaps the two sides of the bar. The third one is a policy, the chance of a move. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        ("footing", "What is 1 + 0.5 + 0.25 + 0.125 + ..., with no end?",
         "2", ["1.875", "No finite number"],
         r"Each new term halves the gap to 2, so the sum is $1/(1 - 0.5) = 2$. "
         "The answer 1.875 stops after four terms. An endless sum of shrinking terms stays finite here. "
         "If this was new, read [Contraction mappings](../math_for_robotics/09_contraction_mapping.py), section 1."),
        (1, "At one edge cell the neighbor values stay fixed. You raise γ from 0.3 to 0.9. Where does p* go?",
         "It stays at the same p", ["It moves to a higher p", "It moves to a lower p"],
         r"A larger $\gamma$ stretches both lines by the same positive factor. That keeps the same move on top (T4). "
         r"So the crossing stays at $p^* = (V_{\text{north}} - V_{\text{cliff}})/(V_{\text{east}} - V_{\text{cliff}})$. "
         r"A higher p would mean that a far-sighted robot fears the cliff more. But $\gamma$ scales the safe move too."),
        (1, "$V_{\\mathrm{east}}$ = 10, $V_{\\mathrm{cliff}}$ = -90 and $V_{\\mathrm{north}}$ = 5. Above which chance p does east win?",
         "0.95", ["0.05", "0.5"],
         r"Set the expected next values equal: $p \cdot 10 + (1-p) \cdot (-90) = 5$, so $p^* = 95/100 = 0.95$. "
         r"The answer 0.05 is the chance of a fall at $p^*$, not $p^*$ itself. "
         "The answer 0.5 compares 5 with 10 and forgets the cliff."),
        (2, "γ = 0.9. What is a reward of 1 at every step, forever, worth?",
         "10", ["9", "No finite number"],
         r"The weights sum to $1/(1 - 0.9) = 10$, and the reward now counts with the weight 1. "
         r"The answer 9 starts the sum one step late, at $\gamma$. The sum stays finite for every $\gamma < 1$."),
        (2, "γ = 0.9, so the horizon is 10 steps. Which share of the total weight do the first 10 steps carry?",
         "65 %", ["100 %", "35 %"],
         r"The share is $1 - 0.9^{10} = 0.65$. The horizon is a soft limit: the steps after it keep the other 35 %. "
         r"The answer 100 % reads the horizon as a hard end. The answer 35 % is the weight of the tail, $0.9^{10}$."),
        (3, "At γ = 0.9 the slip rises from 0 to 0.1. What does the planned path do?",
         "It keeps free rows between itself and the cliff",
         ["It still walks right along the cliff edge", "It stays at the start and never leaves"],
         "With slip, each step along the edge risks a fall worth -100. The max of the Bellman equation "
         "trades a longer path for less risk. At slip 0.1 the path keeps 2 free rows and takes 17 moves, not 13. "
         "The shortest path wins only while no move slips."),
        (3, "No slip, γ = 0.9, and every free cell and the goal pay +0.5. What is each free cell worth?",
         "5", ["0.5", "4.5"],
         r"The goal pays once and ends the stream, so the robot never enters an exit. "
         r"It collects 0.5 forever, worth $0.5/(1 - 0.9) = 5$ (section 2). "
         "The answer 4.5 starts the sum one step late. The answer 0.5 ignores the future."),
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
def test_edge_cell_is_the_general_backup():
    # The edge cell as a small MDP: 0 edge, 1 east cell, 2 cliff, 3 north cell; moves 0 east, 1 north.
    for reward, gamma, prob, v_east, v_cliff, v_north in [(-1.0, 0.9, 0.8, 10.0, -100.0, 5.0),
                                                          (2.0, 0.5, 0.99, 3.0, -20.0, 1.5),
                                                          (0.0, 0.0, 0.3, 1.0, -10.0, 7.0)]:
        p = np.zeros((4, 2, 4))
        p[0, 0, 1], p[0, 0, 2], p[0, 1, 3] = prob, 1.0 - prob, 1.0
        for s in (1, 2, 3):
            p[s, :, s] = 1.0
        values = np.array([0.0, v_east, v_cliff, v_north])
        terminal = np.array([False, True, True, True])
        new, q = bellman_backup(values, np.array([reward, v_east, v_cliff, v_north]), gamma, p, terminal)
        cell = edge_cell(reward, gamma, prob, v_east, v_cliff, v_north)
        assert abs(new[0] - cell["v"]) < 1e-12
        assert abs(q[0, 0] - cell["q_east"]) < 1e-12 and abs(q[0, 1] - cell["q_north"]) < 1e-12


@app.function
def test_switch_point_matches_a_scan():
    # Scan p on a fine grid and find the first p where east beats north.
    ps = np.linspace(0.0, 1.0, 1_000_001)
    for v_east, v_cliff, v_north in [(10.0, -100.0, 5.0), (3.0, -20.0, 1.5), (30.0, -200.0, 0.0)]:
        east_wins = ps * v_east + (1.0 - ps) * v_cliff > v_north
        assert abs(ps[np.argmax(east_wins)] - switch_point(v_east, v_cliff, v_north)) < 2e-6


@app.function
def test_east_and_north_tie_at_the_switch_point():
    # Exact integers: with p = 95/100, 95 * 10 + 5 * (-90) = 500 = 100 * 5, so E_east = V_north.
    # So for every gamma > 0 the two moves tie at p = p* = 0.95, and both are worth R + gamma * V_north.
    assert 95 * 10 + 5 * (-90) == 100 * 5
    assert abs(switch_point(10.0, -90.0, 5.0) - 0.95) < 1e-12
    for gamma in (0.01, 0.5, 0.9, 0.99):
        cell = edge_cell(-1.0, gamma, 0.95, 10.0, -90.0, 5.0)
        assert cell["best"] == "either way"
        assert abs(cell["q_east"] - (-1.0 + gamma * 5.0)) < 1e-12
        assert abs(cell["q_north"] - (-1.0 + gamma * 5.0)) < 1e-12
        assert edge_cell(-1.0, gamma, 0.94, 10.0, -90.0, 5.0)["best"] == "north"
        assert edge_cell(-1.0, gamma, 0.96, 10.0, -90.0, 5.0)["best"] == "east"
    # At gamma = 0 both moves are worth R for every p.
    assert edge_cell(-1.0, 0.0, 0.3, 10.0, -90.0, 5.0)["best"] == "either way"


@app.function
def test_reward_and_discount_do_not_change_the_choice():
    # Random edge cells against the rule "the larger expected next value wins", for gamma > 0 and any R(s).
    # The draws are continuous, so an exact tie has probability 0. Seeded, so the test is deterministic.
    rng = np.random.default_rng(0)
    for _ in range(2000):
        prob, v_east = rng.uniform(0.0, 1.0), rng.uniform(0.0, 30.0)
        v_cliff, v_north = rng.uniform(-200.0, -10.0), rng.uniform(0.0, 30.0)
        want = "east" if prob * v_east + (1.0 - prob) * v_cliff > v_north else "north"
        for r in (-5.0, 0.0, 5.0):
            for g in (0.1, 0.5, 0.99):
                assert edge_cell(r, g, prob, v_east, v_cliff, v_north)["best"] == want


@app.function
def test_weights_sum_to_the_horizon():
    # Brute-force sum of 20,000 weights against the closed form; the tail gamma^20000 is negligible.
    for gamma in (0.5, 0.9, 0.99):
        total = sum(gamma**t for t in range(20_000))
        assert abs(total - horizon(gamma)) < 1e-9 * horizon(gamma)


@app.function
def test_share_of_the_first_n_steps():
    for gamma in (0.5, 0.9, 0.99):
        for n in (1, 5, 10, 100):
            partial = sum(gamma**t for t in range(n))
            assert abs(partial / horizon(gamma) - share_of_first_steps(gamma, n)) < 1e-12


@app.function
def test_steps_for_share_is_the_smallest_n():
    for gamma in (0.5, 0.75, 0.9, 0.95, 0.99):
        for share in (0.5, 0.75, 0.9, 0.99):
            brute = next(k for k in range(1, 100_000) if 1.0 - gamma**k >= share - 1e-12)
            assert steps_for_share(gamma, share) == brute


@app.function
def test_horizon_share_tends_to_one_minus_one_over_e():
    # Textbook limit (1 - 1/H)^H -> 1/e: the first H steps carry 1 - 1/e of the weight when gamma -> 1.
    gamma = 1.0 - 1e-6
    assert abs(share_of_first_steps(gamma, horizon(gamma)) - (1.0 - math.exp(-1.0))) < 1e-6


@app.function
def test_weight_at_the_horizon_stays_below_one_over_e():
    # With x = 1 - gamma, ln(gamma) / x = -(1 + x/2 + x^2/3 + ...): -1 plus negative terms.
    # So gamma^H = exp(series) < 1/e. Check the slider range 0.50 ... 0.99 and the closed form 0.5^2.
    weights = []
    for k in range(50):
        gamma = 0.5 + 0.01 * k
        x = 1.0 - gamma
        series = -sum(x ** (j - 1) / j for j in range(1, 80))
        w = weight_at_horizon(gamma)
        assert abs(w - math.exp(series)) < 1e-12
        assert w < math.exp(-1.0)
        weights.append(w)
    assert all(a < b for a, b in zip(weights, weights[1:]))
    assert abs(weight_at_horizon(0.5) - 0.25) < 1e-15


@app.function
def test_random_stop_gives_the_discounted_return():
    # Monte Carlo: after each step the robot stops with probability 1 - gamma. 400,000 runs give a
    # standard error of about 0.015 for the mean lifetime (gamma = 0.9). The tolerance 0.1 is over
    # 6 standard errors, and the return check uses 6 standard errors: a correct formula fails with a
    # probability below 1e-8.
    gamma = 0.9
    rng = np.random.default_rng(11)
    lives = np.minimum(rng.geometric(1.0 - gamma, size=400_000), 2000)  # the robot collects t = 0 ... life - 1
    assert abs(lives.mean() - horizon(gamma)) < 0.1
    rewards = 1.0 + 0.5 * np.sin(np.arange(2000))
    totals = np.concatenate([[0.0], np.cumsum(rewards)])[lives]  # undiscounted sums over t < life
    discounted = float(np.sum(discount_weights(gamma, 2000) * rewards))
    assert abs(totals.mean() - discounted) < 6.0 * totals.std() / math.sqrt(len(totals))


@app.function
def test_option_value_equals_k_primitive_backups():
    # Back up a chain of k steps one control step at a time, v <- r_t + gamma v, from the state after the skill.
    # The result must equal the option form sum_t gamma^t r_t + gamma^k V(s') up to rounding. Seeded rewards.
    rng = np.random.default_rng(3)
    for gamma in (0.5, 0.9, 0.99):
        for k in (1, 2, 7, 150):
            rewards, v_next = rng.normal(size=k), float(rng.normal() * 10.0)
            v = v_next
            for r in rewards[::-1]:
                v = r + gamma * v
            assert abs(v - option_value(rewards, gamma, v_next)) < 1e-9 * max(1.0, abs(v))


@app.function
def test_mean_discount_of_a_random_length_beats_the_discount_of_the_mean():
    # Jensen: gamma^k is convex in k, so E[gamma^K] >= gamma^E[K], with equality only for a sure length.
    # The retry form must match the series sum over 2,000 tries (the tail is below 1e-12 for these cases).
    for gamma in (0.5, 0.9, 0.99):
        for n in (1, 5, 40):
            assert mean_discount(gamma, [n, 3 * n], [0.5, 0.5]) > gamma ** (2 * n)
            assert abs(mean_discount(gamma, [n], [1.0]) - gamma**n) < 1e-15
            for p in (0.3, 0.8, 1.0):
                j = np.arange(1, 2001, dtype=float)
                series = float(np.sum((1.0 - p) ** (j - 1) * p * gamma ** (n * j)))
                assert abs(series - retry_discount(gamma, n, p)) < 1e-12
                mean_tries = 1.0 / p
                assert retry_discount(gamma, n, p) >= gamma ** (n * mean_tries) - 1e-15


@app.function
def test_value_iteration_matches_the_textbook_4x3_world():
    # Russell and Norvig, AIMA 3rd ed., figure 17.3: gamma = 1, R(s) = -0.04, values to three decimals.
    # At gamma = 1 the sum need not be finite. Value iteration still converges here: every step costs 0.04,
    # and a policy exists that reaches an exit with probability 1 (a proper policy, AIMA section 17.1.2).
    p, reward, terminal, index = aima_4x3_world(-0.04)
    v = value_iteration(p, reward, terminal, 1.0, tol=1e-12)["v"]
    book = {(0, 0): 0.812, (0, 1): 0.868, (0, 2): 0.918, (1, 0): 0.762, (1, 2): 0.660,
            (2, 0): 0.705, (2, 1): 0.655, (2, 2): 0.611, (2, 3): 0.388}
    for cell, value in book.items():
        assert abs(v[index[cell]] - value) < 6e-4


@app.function
def test_value_iteration_solves_the_policy_equations():
    # The fixed point of value iteration equals the exact value of its own greedy policy: a linear solve.
    for slip, gamma in [(0.0, 0.9), (0.1, 0.9), (0.2, 0.99), (0.05, 0.5)]:
        world = cliff_world(slip)
        run = value_iteration(world["p"], world["reward"], world["terminal"], gamma)
        pi = greedy_policy(run["q"], world["terminal"])
        exact = policy_values(world["p"], world["reward"], world["terminal"], gamma, pi)
        assert np.max(np.abs(exact - run["v"])) < 1e-7
        assert run["residual"] < 1e-9


@app.function
def test_reward_on_the_move_gives_the_same_q_values():
    # The form of ex1_mdp.py: in every free cell, Q(s, a) = R(s) + gamma * Q_ex(s, a), so for gamma > 0 the policy is the same.
    for slip, gamma in [(0.0, 0.9), (0.01, 0.9), (0.2, 0.95)]:
        world = cliff_world(slip)
        run = value_iteration(world["p"], world["reward"], world["terminal"], gamma, tol=1e-12)
        v_ex, q_ex = value_iteration_reward_on_move(world, gamma)
        free = ~world["terminal"]
        assert np.allclose(run["q"][free], world["reward"][free, None] + gamma * q_ex[free], atol=1e-8)
        assert np.allclose(run["v"][free], world["reward"][free] + gamma * v_ex[free], atol=1e-8)
        # Any start gives the same V_ex, so the warm start of solve_cliff_world changes no number.
        v_far, _ = value_iteration_reward_on_move(world, gamma, v0=np.full(len(v_ex), 50.0))
        assert np.allclose(v_far, v_ex, atol=1e-8)
        assert np.allclose(solve_cliff_world(gamma, -1.0, -100.0, slip)["v_ex"], v_ex, atol=1e-8)


@app.function
def test_zero_discount_separates_the_two_forms():
    # At gamma = 0 the R(s) form gives Q(s, a) = R(s) for every move: all moves tie.
    # The form of ex1_mdp.py keeps the expected reward of the move. Closed form at the start, slip 0.01:
    # up, down and left give -1 - 33 slip; right falls into the cliff with 1 - slip: -100 (1 - slip) - slip.
    slip = 0.01
    world = cliff_world(slip)
    free = ~world["terminal"]
    run = value_iteration(world["p"], world["reward"], world["terminal"], 0.0)
    assert np.all(run["q"][free] == world["reward"][free, None])
    _, q_ex = value_iteration_reward_on_move(world, 0.0)
    want = [-1.0 - 33.0 * slip] * 3 + [-100.0 * (1.0 - slip) - slip]
    assert np.allclose(q_ex[world["start"]], want, atol=1e-12)


@app.function
def test_slip_pushes_the_path_away_from_the_cliff():
    # Slip 0: the path hugs the cliff and takes the fewest moves. More slip: the path uses higher rows.
    top_row = {}
    for slip in (0.0, 0.01, 0.1):
        world = cliff_world(slip)
        run = value_iteration(world["p"], world["reward"], world["terminal"], 0.9)
        cells, end = planned_path(world, greedy_policy(run["q"], world["terminal"]))
        assert end == "goal"
        top_row[slip] = min(c // world["n_cols"] for c in cells)
        if slip == 0.0:
            assert len(cells) - 1 == fewest_moves(world)
    assert top_row[0.0] > top_row[0.01] > top_row[0.1]


@app.function
def test_the_edge_walk_loses_to_the_detour_at_slip():
    # The best policy of slip 0 walks along the cliff edge. At slip 0.01 its exact value (a linear solve)
    # must match plain policy evaluation V <- R + gamma P_pi V, and lie below the value of the detour.
    gamma, slip = 0.9, 0.01
    calm = solve_cliff_world(gamma, -1.0, -100.0, 0.0)
    world = cliff_world(slip)
    cells, end = planned_path(world, calm["policy"])
    assert end == "goal" and len(cells) - 1 == fewest_moves(world)
    assert free_rows_to_cliff(world, cells) == 0
    n = len(world["reward"])
    p_pi = world["p"][np.arange(n), np.where(world["terminal"], 0, calm["policy"])]
    v = np.zeros(n)
    for _ in range(2000):  # 0.9^2000 is negligible
        v = np.where(world["terminal"], world["reward"], world["reward"] + gamma * (p_pi @ v))
    assert abs(edge_walk_value(gamma, -1.0, -100.0, slip) - v[world["start"]]) < 1e-9
    detour = solve_cliff_world(gamma, -1.0, -100.0, slip)
    assert free_rows_to_cliff(world, detour["path"]) == 1
    assert v[world["start"]] < detour["run"]["v"][world["start"]]


@app.function
def test_start_value_matches_the_closed_form_path_value():
    # With no slip the robot walks the fewest moves, and its value is a finite geometric sum.
    world = cliff_world(0.0)
    for gamma in (0.5, 0.9, 0.99):
        run = value_iteration(world["p"], world["reward"], world["terminal"], gamma)
        assert abs(run["v"][world["start"]] - path_value(-1.0, gamma, fewest_moves(world))) < 1e-8


@app.function
def test_positive_reward_makes_cells_worth_reward_times_horizon():
    # R_free > 0 and no slip: the robot avoids both exits and collects R_free forever, R_free / (1 - gamma).
    world = cliff_world(0.0, step=0.5)
    run = value_iteration(world["p"], world["reward"], world["terminal"], 0.9)
    assert np.allclose(run["v"][~world["terminal"]], 0.5 * horizon(0.9), atol=1e-8)


@app.function
def test_cliff_world_matches_rows_of_grid_world():
    # Four rows P[s][a] of reinforcement_learning/envs/grid_world.py at slip 0.3, copied as
    # (prob, next_state, reward, done). There the reward of a move is the reward of its next cell here.
    rows = {
        (0, 2): [(0.1, 0, -1.0, False), (0.1, 12, -1.0, False), (0.7, 0, -1.0, False), (0.1, 1, -1.0, False)],
        (25, 3): [(0.1, 13, -1.0, False), (0.1, 37, -100.0, True), (0.1, 24, -1.0, False), (0.7, 26, -1.0, False)],
        (35, 1): [(0.1, 23, -1.0, False), (0.7, 47, -1.0, True), (0.1, 34, -1.0, False), (0.1, 35, -1.0, False)],
        (36, 0): [(0.7, 24, -1.0, False), (0.1, 36, -1.0, False), (0.1, 36, -1.0, False), (0.1, 37, -100.0, True)],
    }
    world = cliff_world(0.3)
    assert np.allclose(world["p"].sum(axis=2), 1.0)
    for (s, a), outcomes in rows.items():
        want = np.zeros(world["p"].shape[2])
        for prob, nxt, reward, done in outcomes:
            want[nxt] += prob
            assert world["reward"][nxt] == reward and bool(world["terminal"][nxt]) == done
        assert np.allclose(world["p"][s, a], want, atol=1e-12)


@app.function
def test_solve_cliff_world_keeps_states_apart():
    # The cache of solve_cliff_world must give the asked state, also right after another state.
    for slip in (0.0, 0.1, 0.0):
        solved = solve_cliff_world(0.9, -1.0, -100.0, slip)
        world = cliff_world(slip)
        run = value_iteration(world["p"], world["reward"], world["terminal"], 0.9)
        assert np.allclose(solved["run"]["v"], run["v"], atol=1e-12)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Footing: the expected next value -12 (and the traps -45 and 8), the series 2 and 1.875.
    assert abs(edge_cell(0.0, 1.0, 0.8, 10.0, -100.0, 0.0)["e_east"] + 12.0) < 1e-12
    assert abs(edge_cell(0.0, 1.0, 0.5, 10.0, -100.0, 0.0)["e_east"] + 45.0) < 1e-12
    assert abs(edge_cell(0.0, 1.0, 0.8, 10.0, 0.0, 0.0)["e_east"] - 8.0) < 1e-12
    assert abs(horizon(0.5) - 2.0) < 1e-12 and abs(share_of_first_steps(0.5, 4) * horizon(0.5) - 1.875) < 1e-12
    # Section 1: the switch point 0.95 for every gamma; at the traps 0.05 and 0.5 north still wins.
    assert abs(switch_point(10.0, -90.0, 5.0) - 0.95) < 1e-12
    for gamma in (0.3, 0.9):
        assert edge_cell(-1.0, gamma, 0.95, 10.0, -90.0, 5.0)["best"] == "either way"
        assert edge_cell(-1.0, gamma, 0.05, 10.0, -90.0, 5.0)["best"] == "north"
        assert edge_cell(-1.0, gamma, 0.5, 10.0, -90.0, 5.0)["best"] == "north"
    # Section 2: the endless reward 10 (the trap 9), the share 65 % of the first 10 steps (the tail 35 %).
    assert abs(horizon(0.9) - 10.0) < 1e-9 and abs(0.9 * horizon(0.9) - 9.0) < 1e-9
    assert round(100 * share_of_first_steps(0.9, 10)) == 65 and round(100 * 0.9**10) == 35
    # Section 3: slip 0 hugs the edge in 13 moves; slip 0.1 keeps 2 free rows and takes 17 moves; +0.5 forever is 5.
    calm, slippery = solve_cliff_world(0.9, -1.0, -100.0, 0.0), solve_cliff_world(0.9, -1.0, -100.0, 0.1)
    assert free_rows_to_cliff(calm["world"], calm["path"]) == 0 and len(calm["path"]) - 1 == fewest_moves(calm["world"]) == 13
    assert slippery["end"] == "goal" and free_rows_to_cliff(slippery["world"], slippery["path"]) == 2
    assert len(slippery["path"]) - 1 == 17
    world = cliff_world(0.0, step=0.5)
    run = value_iteration(world["p"], world["reward"], world["terminal"], 0.9)
    assert np.allclose(run["v"][~world["terminal"]], 5.0, atol=1e-8)
    assert abs(0.5 * 0.9 * horizon(0.9) - 4.5) < 1e-9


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
    # Markov decision processes and the Bellman equation

    A robot walks on a grid next to a cliff, and each move can slip.
    For each cell it needs one number: the discounted sum of rewards that it can still expect from there.
    The Bellman equation ties the number of each cell to the numbers of its neighbors.

    | Where this idea lives in the repository | File |
    |---|---|
    | Exercise 1: value iteration and policy iteration | [`reinforcement_learning/exercises/ex1_mdp.py`](../../reinforcement_learning/exercises/ex1_mdp.py) |
    | Cliff Walking with slip: the model `P[s][a]` | [`reinforcement_learning/envs/grid_world.py`](../../reinforcement_learning/envs/grid_world.py) |
    | Value iteration on Cliff Walking, with plots. It runs after you complete exercise 1. | [`reinforcement_learning/scripts/run_value_iteration.py`](../../reinforcement_learning/scripts/run_value_iteration.py) |
    | Robot skills that an agent calls as tools; each result reports its duration: Stages 1 and 4 | [`integrations/dimos/README.md`](../../integrations/dimos/README.md) |
    | A job that runs in control steps until its arrival time, and an agent loop of rule repairs | [`integrations/rua/README.md`](../../integrations/rua/README.md) |

    Notation: $s$ is a cell and $a$ is a move. $R(s)$ is the reward in $s$.
    $P(s' \mid s, a)$ is the chance that move $a$ lands in $s'$. $\gamma$ is the discount, with $0 \le \gamma < 1$.
    Cells, moves, $P$, $R$ and $\gamma$ together form a Markov decision process (MDP).
    Markov means: the next cell depends only on the current cell and the move, not on the earlier path.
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
    ## 1. One cell looks one step ahead

    The robot must choose a move in every cell. A move is only as good as the rest of the walk after it.
    How can one cell judge the whole rest of the walk? Give each cell one number: its value $V(s)$ (T1).
    The robot gets $R(s)$ now, and the rest of the walk starts in the next cell $s'$.
    By the Markov property (T2), that rest is the same problem again, worth $V(s')$.
    A move can land in several cells, so weigh each $V(s')$ by its chance (T3). Then take the best move.
    The discount $\gamma$ shrinks everything that comes later:

    $$V(s) = R(s) + \gamma \max_a \sum_{s'} P(s' \mid s, a)\, V(s').$$

    The value of one move $a$ is $Q(s, a) = R(s) + \gamma \sum_{s'} P(s' \mid s, a)\, V(s')$, so $V(s) = \max_a Q(s, a)$.

    Which move should a cell on the cliff edge take? The move east reaches the east cell with the chance $p$. Otherwise the robot slips into the cliff.
    The move north reaches a safe cell for sure. So the sum has two terms for east and one term for north.
    Here you set the values $V_{\text{east}}$, $V_{\text{cliff}}$ and $V_{\text{north}}$ of the three next cells yourself.
    Sources: Russell and Norvig, *AIMA* 3rd edition, section 17.2, equation 17.5.
    Sutton and Barto (2018), section 3.6, equation 3.19, write the same equation with the reward on the move.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, WEIGHT, mo):
    edge = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"V(s) &= \note{er}{\tangle{R}} + \note{eg}{\tangle{gamma}} \cdot "
                r"\max\bigl(E_{\text{east}},\ 1 \cdot \note{en}{\tangle{vn}}\bigr) \\"
                r"E_{\text{east}} &= \note{ep}{\tangle{p}} \cdot \note{ee}{\tangle{ve}} + (1 - \tangle{p}) \cdot "
                r"\bigl(\note{ec}{\tangle{vc}}\bigr)"
                r"\end{aligned}"
            ),
            parameters={
                "R": {"value": -1.0, "min_value": -5, "max_value": 5, "step": 0.1, "digits": 1, "color": DATA},
                "gamma": {"value": 0.9, "min_value": 0, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
                "vn": {"value": 5.0, "min_value": 0, "max_value": 30, "step": 0.5, "digits": 1, "color": STATE},
                "p": {"value": 0.8, "min_value": 0, "max_value": 1, "step": 0.01, "digits": 2, "color": WEIGHT},
                "ve": {"value": 10.0, "min_value": 0, "max_value": 30, "step": 0.5, "digits": 1, "color": STATE},
                "vc": {"value": -100.0, "min_value": -200, "max_value": -10, "step": 5, "digits": 0, "color": STATE},
            },
            notes={
                "er": "reward for being in this cell",
                "eg": "discount: weight of the next step",
                "en": "value of the safe cell north",
                "ep": "chance that the east move works",
                "ee": "value of the cell east",
                "ec": "value of the cliff",
            },
            theme="light",
        )
    )
    return (edge,)


@app.cell(hide_code=True)
def _(ObservablePlot, edge, mo):
    _v, _v0 = edge.values, edge.committed_values
    cell_now = edge_cell(_v["R"], _v["gamma"], _v["p"], _v["ve"], _v["vc"], _v["vn"])
    p_star = switch_point(_v["ve"], _v["vc"], _v["vn"])
    _looks_ahead = _v["gamma"] > 0
    _rows, _before = [], []
    for _p in np.linspace(0.0, 1.0, 101):
        _c = edge_cell(_v["R"], _v["gamma"], float(_p), _v["ve"], _v["vc"], _v["vn"])
        _c0 = edge_cell(_v0["R"], _v0["gamma"], float(_p), _v0["ve"], _v0["vc"], _v0["vn"])
        _rows += [{"p": float(_p), "q": _c["q_east"], "move": "east"},
                  {"p": float(_p), "q": _c["q_north"], "move": "north"}]
        _before += [{"p": float(_p), "q": _c0["q_east"], "move": "east"},
                    {"p": float(_p), "q": _c0["q_north"], "move": "north"}]
    _now = [{"p": _v["p"], "q": cell_now["q_east"], "move": "east"},
            {"p": _v["p"], "q": cell_now["q_north"], "move": "north"}]
    _qs = [_r["q"] for _r in _rows + _before]
    _pad = max(1.0, 0.06 * (max(_qs) - min(_qs)))
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["east", "north"], range: ["#246bce", "#444444"] },
            x: { domain: [0, 1], grid: true, label: "chance p that the east move works" },
            y: { domain: [lo, hi], grid: true, label: "Q(s, a) = R + γ · Σ P(s'|s,a) V(s')" },
            marks: [
                Plot.line(before, { x: "p", y: "q", z: "move", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "p", y: "q", stroke: "move", strokeWidth: 2.5 }),
                Plot.ruleX(pstar, { stroke: "#6f5cbd", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.ruleX([p], { stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(now, { x: "p", y: "q", fill: "move", r: 5, stroke: "white" }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "now": _now, "p": _v["p"],
                   "pstar": [p_star] if _looks_ahead and p_star <= 1.0 else [],
                   "lo": min(_qs) - _pad, "hi": max(_qs) + _pad},
        width=620,
        height=300,
    )
    if not _looks_ahead:
        _cross = r"With $\gamma = 0$ both lines lie on $Q = R(s)$, so there is no switch point."
    elif p_star <= 1.0:
        _cross = rf"The violet dashed rule marks the switch point $p^* = {p_star:.3f}$."
    else:
        _cross = rf"East never wins: the switch point $p^* = {p_star:.3f}$ exceeds every possible chance."
    mo.vstack(
        [
            edge,
            _plot,
            mo.md(
                rf"""
                $E_{{\text{{east}}}} = {_v["p"]:.2f} \cdot {_v["ve"]:.1f} + {1 - _v["p"]:.2f} \cdot ({_v["vc"]:.0f}) = {cell_now["e_east"]:.2f}$.
                So $Q(\text{{east}}) = {cell_now["q_east"]:.2f}$ and $Q(\text{{north}}) = {cell_now["q_north"]:.2f}$.
                The robot goes **{cell_now["best"]}**, and $V(s) = {cell_now["v"]:.2f}$.
                Blue line: east. Dark gray line: north. The magenta rule marks your $p$. {_cross}
                While you drag, dashed gray lines keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return cell_now, p_star


@app.cell(hide_code=True)
def _(cell_now, edge, mo, p_star):
    _v = edge.values
    _p, _reward = _v["p"], _v["R"]
    _rule = (r"$p^* = (V_{\text{north}} - V_{\text{cliff}}) / (V_{\text{east}} - V_{\text{cliff}})"
             rf" = {p_star:.3f}$")
    if _v["gamma"] == 0:
        _observe = (rf"With $\gamma = 0$ the robot does not look ahead: both moves are worth $R(s) = {_reward:.1f}$. "
                    r"Both lines lie on top of each other, so no switch point exists. "
                    rf"For every $\gamma > 0$ the switch point is {_rule}.")
    else:
        if cell_now["best"] == "either way":
            _why = (rf"Your $p = {_p:.2f}$ equals $p^*$. "
                    r"Both moves have the same expected next value, so both moves are best.")
        elif cell_now["best"] == "east":
            _why = rf"Your $p = {_p:.2f}$ lies above $p^*$, so east wins."
        else:
            _why = rf"Your $p = {_p:.2f}$ lies below $p^*$, so north wins."
        _observe = (rf"The switch point is {_rule}. "
                    r"$R(s)$ shifts both lines, and $\gamma$ stretches both lines. So the crossing stays at $p^*$. "
                    rf"With the neighbor values held fixed, only the expected value of the next cell picks the move. {_why}")
    mo.md(rf"""
    **Analogy.** You choose a way home: a short way over a slippery log, or a long dry way.
    You weigh each way by its average outcome, and you take the better one.

    **Do.** Predict first, then drag to check:

    1. Drag $\gamma$ from 0.90 down to 0.30. Does the best move change?
    2. Raise $V_{{\text{{north}}}}$ from 5 to 8. Does $p^*$ move left or right?
    3. Drag the cliff value to $-20$. Compute the new $p^*$ by hand first.

    **Observe.** {_observe}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_edge = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_edge])
    return (check_edge,)


@app.cell(hide_code=True)
def _(check_edge, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_edge.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The discount sets a horizon

    The value adds rewards without end (T1). Why does that sum stay finite, and how far ahead does the robot look?
    Section 1 used $\gamma$ but left both questions open.
    A reward $t$ steps ahead counts with the weight $\gamma^t$. For $\gamma < 1$ the weights form a geometric series with a finite sum:

    $$\sum_{t=0}^{\infty} \gamma^t = \frac{1}{1-\gamma} \approx \text{horizon}.$$

    So a reward $r$ at every step, forever, is worth $r/(1-\gamma)$.
    The robot acts as if it looked about $1/(1-\gamma)$ steps ahead.
    The first $n$ steps carry the share $1 - \gamma^n$ of the total weight.
    A second reading: after each step the robot stops with the chance $1 - \gamma$. Then it lives $1/(1-\gamma)$ steps on average.
    Sources: Sutton and Barto (2018), section 3.3, equation 3.10; Puterman (1994), section 5.3.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    discount = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{horizon} &\approx \sum_{t=0}^{\infty} \gamma^t = \frac{1}{1 - \note{hg}{\tangle{gamma}}} \\"
                r"\text{share}(n) &= 1 - \gamma^{n}, \qquad n = \note{hn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "gamma": {"value": 0.9, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
                "n": {"value": 5, "min_value": 1, "max_value": 300, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"hg": "discount: weight of one step ahead", "hn": "number of first steps in the share"},
            theme="light",
        )
    )
    return (discount,)


@app.cell(hide_code=True)
def _(ObservablePlot, discount, mo):
    _g, _n = discount.values["gamma"], int(round(discount.values["n"]))
    _g0 = discount.committed_values["gamma"]
    _h = horizon(_g)
    _t_max = int(min(400, max(3 * _h, _n + 5, 20)))
    _w = discount_weights(_g, _t_max + 1)
    _bars = [{"t": t, "t1": t + 1, "w": float(w), "first": t < _n} for t, w in enumerate(_w)]
    # The weights before the drag, as a dashed curve; hidden while they equal the weights now.
    _before = ([] if _g0 == _g else
               [{"t": t + 0.5, "w": float(w)} for t, w in enumerate(discount_weights(_g0, _t_max + 1))])
    _weights_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, tmax], label: "step t" },
            y: { domain: [0, 1], grid: true, label: "weight γ^t" },
            marks: [
                Plot.rectY(bars.filter(d => d.first), { x1: "t", x2: "t1", y: "w", fill: "#6f5cbd", fillOpacity: 0.85 }),
                Plot.rectY(bars.filter(d => !d.first), { x1: "t", x2: "t1", y: "w", fill: "#c8c8c8" }),
                Plot.line(before, { x: "t", y: "w", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([h], { stroke: "#222222", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([{ x: h, label: "horizon" }], { x: "x", text: "label", frameAnchor: "top", textAnchor: "start", dx: 5, dy: 6, fill: "#222222" }),
            ],
        })
        """,
        variables={"bars": _bars, "before": _before, "h": _h, "tmax": _t_max + 1},
        width=420,
        height=260,
    )
    _shares = [{"n": k, "s": float(share_of_first_steps(_g, k))} for k in range(_t_max + 2)]
    _marks = [{"n": _n, "s": float(share_of_first_steps(_g, _n)), "who": "your n"},
              {"n": _h, "s": float(share_of_first_steps(_g, _h)), "who": "horizon"}]
    _share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, tmax], label: "steps n" },
            y: { domain: [0, 1], grid: true, label: "share 1 − γ^n" },
            marks: [
                Plot.ruleX([h], { stroke: "#222222", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.line(shares, { x: "n", y: "s", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(marks.filter(d => d.who === "your n"), { x: "n", y: "s", fill: "#6f5cbd", r: 5, stroke: "white" }),
                Plot.dot(marks.filter(d => d.who === "horizon"), { x: "n", y: "s", fill: "#222222", r: 4, stroke: "white" }),
            ],
        })
        """,
        variables={"shares": _shares, "marks": _marks, "h": _h, "tmax": _t_max + 1},
        width=280,
        height=260,
    )
    mo.vstack(
        [
            discount,
            mo.hstack([_weights_plot, _share_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the weight $\gamma^t$ of each step. Violet bars: the first $n = {_n}$ steps. Gray bars: the steps after them.
                Right: the share $1 - \gamma^n$ that the first $n$ steps carry. The violet dot is your $n$, the black dot the horizon.
                The dashed black line marks the horizon $1/(1-\gamma) = {_h:.1f}$ steps.
                While you drag, a dashed gray curve keeps the weights from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(discount, mo):
    _g, _n = discount.values["gamma"], int(round(discount.values["n"]))
    _h = horizon(_g)
    _w_h = weight_at_horizon(_g)
    _gap = 100.0 * (1.0 - _w_h * math.e)
    _target = 0.9
    _n_target = steps_for_share(_g, _target)
    mo.md(rf"""
    **Analogy.** The battery of a robot may die after each step, with the chance $1 - \gamma$.
    So it lasts $1/(1-\gamma)$ steps on average, and the far future hardly matters to it.

    **Do.** Predict first, then drag to check:

    1. Predict the horizon for $\gamma = 0.50$. Then drag $\gamma$ down to check.
    2. Drag $\gamma$ from 0.90 to 0.99. How many times longer is the horizon?
    3. Set $n$ equal to the horizon. Which share of the weight do the first $n$ steps carry?

    **Observe.** Now the horizon is ${_h:.1f}$ steps. The first $n = {_n}$ steps carry ${100 * share_of_first_steps(_g, _n):.1f}$ % of the weight.
    A reward at the horizon keeps the weight $\gamma^{{1/(1-\gamma)}} = {_w_h:.3f}$, which is ${_gap:.1f}$ % below $1/e = {math.exp(-1.0):.3f}$.
    The gap closes as $\gamma$ goes to 1, but the weight never reaches $1/e$.
    For ${100 * _target:.0f}$ % of the weight the robot needs ${_n_target}$ steps: ${_n_target / _h:.1f}$ horizons.
    """)
    return


@app.cell(hide_code=True)
def _(discount, mo):
    _g, _n = discount.values["gamma"], int(round(discount.values["n"]))
    _x = skill_example()
    _steps = round(_x["seconds"] / _x["dt"])
    _even = mean_discount(_g, [_n, 3 * _n], [0.5, 0.5])
    mo.md(rf"""
    The horizon counts decisions, not seconds.
    A motor loop with a step of {_x["dt"]} s and $\gamma = {_x["gamma"]}$ looks about {horizon(_x["gamma"]) * _x["dt"]:.0f} s ahead.
    A robot agent often decides less often. It calls a skill, such as a pick, and the skill runs for $k$ control steps.
    Sutton, Precup and Singh (1999) call such a skill an option. The time between two decisions then varies.
    The Bellman equation of this semi-Markov process discounts the value after the skill by $\gamma^k$:

    $$Q(s, o) = \mathbb{{E}}\Big[\sum_{{t=0}}^{{k-1}} \gamma^t r_t + \gamma^k\, V(s')\Big].$$

    A skill of {_x["seconds"]:.0f} s is {_steps} control steps. At $\gamma = {_x["gamma"]}$ the next decision keeps the weight {_x["gamma"] ** _steps:.3f}.

    **Do.** Read $n$ as the length of one skill in control steps. Predict $\gamma^n$ for $n$ = the horizon, then drag to check.

    **Observe.** At $\gamma = {_g:.2f}$, a skill of $n = {_n}$ steps hands the next decision the weight $\gamma^n = {_g ** _n:.3f}$.
    A skill that takes $n$ or $3n$ steps with equal chance gives $\mathbb{{E}}[\gamma^K] = {_even:.3f}$.
    Its mean length $2n$ would give only $\gamma^{{2n}} = {_g ** (2 * _n):.3f}$. The backup needs the mean of $\gamma^K$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_horizon = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_horizon])
    return (check_horizon,)


@app.cell(hide_code=True)
def _(check_horizon, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_horizon.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Every cell at once: the fixed point

    Section 1 took the values of the neighbors as given. But each neighbor needs the values of its own neighbors.
    So the equation holds in every free cell at once. Where can a solution start, if every cell waits for another?
    In a goal or cliff cell the episode ends, so there $V(s) = R(s)$.
    Value iteration starts with $V = 0$. Then it applies the right side to every free cell, again and again.
    Each sweep carries the news of the goal and of the cliff one cell further.
    Why does this settle? The discount weighs the next values by $\gamma$ (section 2).
    For $\gamma < 1$ each sweep shrinks the largest error by at least the factor $\gamma$ (*AIMA*, section 17.2.3).
    So the values approach one unique solution: the fixed point $V^*$.

    The grid is the Cliff Walking world of exercise 1. The start is bottom left, the goal bottom right, the cliff between them.
    Each free cell and the goal pay $R_{\text{free}}$. A cliff cell pays $R_{\text{cliff}}$.
    A move goes as intended with the chance $1 - \text{slip}$. Otherwise one of the three other moves happens.
    A move into the border keeps the robot in its cell. The arrows form a policy: one move for each cell.
    In the grid, $\gamma$ and the rewards also change the values $V(s')$ of the neighbors.
    So here, unlike in section 1, they can change the best move.
    Sources: Sutton and Barto (2018), example 6.6. There a fall sends the robot back to the start, and no move slips.
    Here, as in `grid_world.py`, a fall ends the episode, and each move can slip.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    grid = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"V(s) &= R(s) + \note{wg}{\tangle{gamma}} \cdot \max_a \sum_{s'} P(s' \mid s, a)\, V(s') \\"
                r"R_{\text{free}} &= \note{wr}{\tangle{rfree}},\quad R_{\text{cliff}} = \note{wc}{\tangle{cliff}},"
                r"\quad \text{slip} = \note{wp}{\tangle{slip}}"
                r"\end{aligned}"
            ),
            parameters={
                "gamma": {"value": 0.9, "min_value": 0, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
                "rfree": {"value": -1.0, "min_value": -10, "max_value": 2, "step": 0.1, "digits": 1, "color": DATA},
                "cliff": {"value": -100.0, "min_value": -200, "max_value": 0, "step": 5, "digits": 0, "color": DATA},
                "slip": {"value": 0.01, "min_value": 0, "max_value": 0.6, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "wg": "discount: weight of the next cell",
                "wr": "reward of each free cell and the goal",
                "wc": "reward of a cliff cell",
                "wp": "chance that a move goes astray",
            },
            theme="light",
        )
    )
    return (grid,)


@app.cell(hide_code=True)
def _(ObservablePlot, grid, mo):
    _v, _v0 = grid.values, grid.committed_values
    solved = solve_cliff_world(_v["gamma"], _v["rfree"], _v["cliff"], _v["slip"])
    _solved0 = solve_cliff_world(_v0["gamma"], _v0["rfree"], _v0["cliff"], _v0["slip"])
    _world, _run, _policy = solved["world"], solved["run"], solved["policy"]
    _path = solved["path"]
    _run0, _path0 = _solved0["run"], _solved0["path"]
    _n_rows, _n_cols = _world["n_rows"], _world["n_cols"]
    _free = ~_world["terminal"]
    _lo, _hi = float(_run["v"][_free].min()), float(_run["v"][_free].max())
    _hi = _hi if _hi - _lo > 1e-9 else _lo + 1.0
    _cells = []
    for _s, _val in enumerate(_run["v"]):
        _row, _col = divmod(_s, _n_cols)
        _kind = "goal" if _s == _world["goal"] else ("cliff" if _world["terminal"][_s] else "free")
        _dark = _kind == "free" and (_val - _lo) / (_hi - _lo) > 0.55
        _cells.append({"x1": _col, "x2": _col + 1, "y1": _row, "y2": _row + 1, "cx": _col + 0.5, "cy": _row + 0.5,
                       "v": float(_val), "kind": _kind, "dark": bool(_dark),
                       "arrow": "↑↓←→"[_policy[_s]] if _kind == "free" else "", "label": f"{_val:.1f}"})
    _on_path = [_cells[_c] for _c in dict.fromkeys(_path) if _cells[_c]["kind"] != "cliff"]
    _into_cliff = [_cells[_c] for _c in dict.fromkeys(_path) if _cells[_c]["kind"] == "cliff"]
    # The path before the last drag, as a dashed line through the cell centers; hidden while it equals the path.
    _line0 = ([] if _path0 == _path else
              [{"x": _c % _n_cols + 0.5, "y": _c // _n_cols + 0.5} for _c in _path0])
    # The cliff label sits in the middle of a cliff cell, not on the gap between two cells.
    _labels = [{"x": (_n_cols - 1) // 2 + 0.5, "y": _n_rows - 0.5, "t": "cliff"},
               {"x": _n_cols - 0.5, "y": _n_rows - 0.5, "t": "goal"}]
    _grid_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginTop: 4, marginBottom: 4, marginLeft: 4, marginRight: 4,
            x: { domain: [0, ncols], axis: null },
            y: { domain: [0, nrows], reverse: true, axis: null },
            color: { type: "linear", domain: [lo, hi], range: ["#f2f6fc", "#246bce"], legend: true,
                     label: "V(s) of the free cells", marginLeft: 20, marginRight: 20 },
            marks: [
                Plot.rect(cells.filter(d => d.kind === "free"), { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "v", inset: 1 }),
                Plot.rect(cells.filter(d => d.kind === "cliff"), { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#444444", inset: 1 }),
                Plot.rect(cells.filter(d => d.kind === "goal"), { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#147a68", inset: 1 }),
                Plot.rect(path, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "none", stroke: "#222222", strokeWidth: 2.5, inset: 2.5 }),
                Plot.rect(fall, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "none", stroke: "#ffffff", strokeWidth: 2.5, inset: 2.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 2, strokeDasharray: "5,4" }),
                Plot.text(cells.filter(d => d.kind === "free" && !d.dark), { x: "cx", y: "cy", text: "arrow", fill: "#222222", fontSize: 18, dy: -6 }),
                Plot.text(cells.filter(d => d.kind === "free" && d.dark), { x: "cx", y: "cy", text: "arrow", fill: "#ffffff", fontSize: 18, dy: -6 }),
                Plot.text(cells.filter(d => d.kind === "free" && !d.dark), { x: "cx", y: "cy", text: "label", fill: "#222222", fontSize: 10, dy: 13 }),
                Plot.text(cells.filter(d => d.kind === "free" && d.dark), { x: "cx", y: "cy", text: "label", fill: "#ffffff", fontSize: 10, dy: 13 }),
                Plot.text(labels, { x: "x", y: "y", text: "t", fill: "#ffffff", fontSize: 13, fontWeight: "bold" }),
            ],
        })
        """,
        variables={"cells": _cells, "path": _on_path, "fall": _into_cliff, "before": _line0, "labels": _labels,
                   "lo": _lo, "hi": _hi, "ncols": _n_cols, "nrows": _n_rows},
        width=620,
        height=215,
    )

    def _thin(history):
        # At most about 300 points per curve: a long run (a high discount) keeps the plot light.
        _every = max(1, math.ceil(len(history) / 300))
        _keep = sorted(set(range(0, len(history), _every)) | {len(history) - 1})
        return [{"k": _k + 1, "v": float(history[_k])} for _k in _keep]

    _hist, _hist0 = _thin(_run["history"]), _thin(_run0["history"])
    _sweep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { grid: true, label: "sweep k" },
            y: { grid: true, label: "V(start) after sweep k" },
            marks: [
                Plot.ruleY([vstar], { stroke: "#222222", strokeDasharray: "6,4" }),
                Plot.line(before, { x: "k", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(hist, { x: "k", y: "v", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(hist.length <= 60 ? hist : [], { x: "k", y: "v", fill: "#246bce", r: 2 }),
            ],
        })
        """,
        variables={"hist": _hist, "before": _hist0, "vstar": float(_run["v"][_world["start"]])},
        width=620,
        height=190,
    )
    _res = _run["residual"]
    if _res > 0.0:
        _mant, _exp = f"{_res:.1e}".split("e")
        _res_tex = rf"{_mant} \times 10^{{{int(_exp)}}}"
    else:
        _res_tex = "0"
    mo.vstack(
        [
            grid,
            _grid_plot,
            _sweep_plot,
            mo.md(
                rf"""
                Value iteration stopped after {_run["sweeps"]} sweeps. The largest Bellman residual is ${_res_tex}$.
                So the equation holds in all {int(_free.sum())} free cells.
                Top: the value $V(s)$ and the best move of each free cell. Teal: goal. Dark gray: cliff.
                The outlined cells form the planned path from the start, bottom left, without slips.
                Bottom: $V(\text{{start}})$ after each sweep. The dashed black line is the fixed point $V^*(\text{{start}})$.
                While you drag, dashed gray lines keep the path and the sweep curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (solved,)


@app.cell(hide_code=True)
def _(grid, mo, solved):
    _v = grid.values
    _world, _run = solved["world"], solved["run"]
    _path, _end = solved["path"], solved["end"]
    _moves = len(_path) - 1
    if _end == "goal":
        _free_rows = free_rows_to_cliff(_world, _path)
        if _free_rows == 0:
            _path_text = f"reaches the goal in {_moves} moves. It walks right along the cliff edge"
        else:
            _path_text = (f"reaches the goal in {_moves} moves. It keeps {_free_rows} free "
                          f"row{'s' if _free_rows > 1 else ''} between itself and the cliff")
    elif _end == "cliff":
        _path_text = f"jumps into the cliff after {_moves} move{'s' if _moves != 1 else ''}"
    elif _path[-1] == _path[-2]:
        _k = _moves - 1
        _lead = "At the start" if _k == 0 else f"After {_k} move{'s' if _k != 1 else ''}"
        _path_text = f"never reaches an exit. {_lead}, its best move hits the border, so the robot stays in that cell"
    else:
        _path_text = f"never reaches an exit. After {_moves} moves it comes back to a cell that it visited"
    _h = horizon(_v["gamma"])
    _start = _world["start"]
    mo.md(rf"""
    **Analogy.** News travels along a row of houses: in each round, every house updates its view from its neighbors.
    After enough rounds, the views hardly change any more.

    **Do.** Predict first, then drag to check:

    1. Drag the slip from 0.01 down to 0. Which row does the path use now?
    2. Drag $\gamma$ down to 0.30. Does the robot still walk to the goal?
    3. Drag $R_{{\text{{free}}}}$ up to $+0.5$. What are the cells far from both exits worth?

    **Observe.** The planned path {_path_text}. $V(\text{{start}}) = {_run["v"][_start]:.2f}$.
    The horizon is $1/(1-\gamma) = {_h:.1f}$ steps, and the goal lies {fewest_moves(_world)} moves from the start.
    A robot that never leaves collects $R_{{\text{{free}}}}/(1-\gamma) = {_v["rfree"] * _h:.2f}$.
    In the form of `ex1_mdp.py`, with the reward on the move, the start is worth $V_{{\text{{ex}}}}(\text{{start}}) = {solved["v_ex"][_start]:.2f}$.
    The two forms agree through $V(s) = R(s) + \gamma\, V_{{\text{{ex}}}}(s)$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_grid = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_grid])
    return (check_grid,)


@app.cell(hide_code=True)
def _(check_grid, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_grid.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Bellman equation from the definition of the value": mo.md(r"""
            Why start from the definition? Every step below must follow from what the value means (T1).
            The value is the best expected discounted sum of rewards from $s$ on, with $0 \le \gamma < 1$:
            $V(s) = \max_\pi \mathbb{E}\big[\sum_{t \ge 0} \gamma^t R(s_t) \mid s_0 = s\big]$.
            Why split off the first term? $R(s)$ comes for sure, and the rest of the sum starts one step later.
            Why can the maximum move inside? A best plan picks its later moves separately for each next cell $s'$.
            The mean over $s'$ weighs each next cell by its chance (T3). So the maximum over plans moves inside the sum over $s'$:

            $$V(s) = R(s) + \gamma \max_a \sum_{s'} P(s' \mid s, a)\,\max_\pi \mathbb{E}\Big[\sum_{t \ge 0} \gamma^t R(s_{t+1}) \,\Big|\, s_1 = s'\Big].$$

            Why is the inner maximum a value again? The Markov property (T2) says that the future after $s_1$ depends only on $s_1$.
            So the inner maximum is the same problem, started in $s'$: it equals $V(s')$.
            That gives $V(s) = R(s) + \gamma \max_a \sum_{s'} P(s' \mid s, a)\, V(s')$ in every free cell.
            In a goal or cliff cell the episode ends, so there $V(s) = R(s)$.
            For $\gamma < 1$ each sweep of value iteration shrinks the largest error by at least the factor $\gamma$.
            So the equation has exactly one solution $V^*$ (*AIMA*, section 17.2.3).
            The test `test_value_iteration_solves_the_policy_equations` solves the linear equations of the greedy policy.
            Their solution equals the result of value iteration.
            The test `test_value_iteration_matches_the_textbook_4x3_world` reproduces figure 17.3 of *AIMA*.
            Like the book, it uses $\gamma = 1$, where the sum can grow without bound.
            Value iteration still converges there: each step costs 0.04, and some policy reaches an exit for sure.
            """),
            "Derivation: the switch point at the cliff edge": mo.md(r"""
            Why look for a tie? Below the tie one move wins, above it the other one does.
            East and north tie when $R + \gamma\,\big(p V_{\text{east}} + (1-p) V_{\text{cliff}}\big) = R + \gamma V_{\text{north}}$.
            Why can $R$ and $\gamma$ go? Both moves add the same $R$ and share the same factor $\gamma > 0$ (T4).
            Subtract $R$. For $\gamma > 0$, divide by $\gamma$: $p V_{\text{east}} + (1-p) V_{\text{cliff}} = V_{\text{north}}$.
            The widget keeps $V_{\text{east}} > V_{\text{cliff}}$. So solve for $p$:
            $p^* = (V_{\text{north}} - V_{\text{cliff}})/(V_{\text{east}} - V_{\text{cliff}})$.
            Neither $R$ nor $\gamma$ appears. The left side grows with $p$, so east wins for $p > p^*$.
            At $\gamma = 0$ both moves are worth $R$ for every $p$, and no switch point exists.
            The test `test_switch_point_matches_a_scan` finds the same $p^*$ on a fine grid of $p$.
            The test `test_east_and_north_tie_at_the_switch_point` checks a tie at $p = p^*$ with exact integers.
            The test `test_reward_and_discount_do_not_change_the_choice` compares random cells with the larger expected next value.
            The test `test_edge_cell_is_the_general_backup` compares the two-move formula with the general backup.
            """),
            "Derivation: the geometric series and the horizon": mo.md(rf"""
            Let $S = 1 + \gamma + \gamma^2 + \dots$. For $\gamma < 1$ this series converges, so $S$ is a finite number.
            Why multiply by $\gamma$? It shifts the series by one step, and the shifted series lacks only the first term.
            Then $\gamma S = \gamma + \gamma^2 + \dots$. So $S - \gamma S = 1$, and $S = 1/(1-\gamma)$.
            At $\gamma = 1$ the series diverges, and this step fails.
            The first $n$ terms add up to $(1-\gamma^n)/(1-\gamma)$: the share $1 - \gamma^n$ of $S$.
            Put $n = H = 1/(1-\gamma)$. Then $\gamma^H = (1 - 1/H)^H$.
            This weight stays below $1/e$, and it tends to $1/e$ for a large $H$.
            So the first $H$ steps carry more than $1 - 1/e = {100 * (1 - math.exp(-1.0)):.0f}$ % of the weight.
            Tests: `test_weights_sum_to_the_horizon`, `test_share_of_the_first_n_steps`,
            `test_horizon_share_tends_to_one_minus_one_over_e`, `test_weight_at_the_horizon_stays_below_one_over_e`
            and `test_steps_for_share_is_the_smallest_n`.
            """),
            "Derivation: a skill of k steps, an option": mo.md(r"""
            Let a skill $o$ run $k$ control steps from $s$ and stop in $s'$.
            Why split the return after step $k$? There the agent decides again, in $s'$.
            Write the return from $s$ and split it after step $k$:
            $G = \sum_{t=0}^{k-1}\gamma^t r_t + \gamma^k \sum_{t \ge 0}\gamma^t r_{k+t}$.
            The second sum is the return from $s'$, so its mean is $V(s')$ by the Markov property (T2).
            This gives $Q(s, o) = \mathbb{E}\big[\sum_{t<k}\gamma^t r_t + \gamma^k V(s')\big]$.
            The same result comes from $k$ backups of one step each, along the path of the skill.
            When $k$ is random, $\gamma^K$ stays inside the mean. The function $k \mapsto \gamma^k$ is convex.
            So Jensen's inequality gives $\mathbb{E}[\gamma^K] \ge \gamma^{\mathbb{E}[K]}$.
            A skill that succeeds with the chance $p$ and repeats until it succeeds takes $kN$ steps, with a geometric $N$.
            The geometric series gives $\mathbb{E}[\gamma^{kN}] = p\gamma^k / \big(1 - (1-p)\gamma^k\big)$.
            Source: Sutton, Precup and Singh (1999), *Artificial Intelligence* 112, sections 2 and 3.
            Tests: `test_option_value_equals_k_primitive_backups`, `test_mean_discount_of_a_random_length_beats_the_discount_of_the_mean`.
            """),
            "Derivation: the discount as a random stop": mo.md(r"""
            Why read the discount as a stop? It turns the weight $\gamma^t$ into a chance that you can count in steps.
            Let the robot stop after each step with the chance $1-\gamma$. It still runs at step $t$ with the chance $\gamma^t$.
            So the expected sum of its rewards, with no discount, is $\sum_t \gamma^t r_t$: the discounted return.
            Its lifetime $L$ has a geometric distribution with the mean $\mathbb{E}[L] = 1/(1-\gamma)$: the horizon.
            The Monte Carlo test `test_random_stop_gives_the_discounted_return` checks both claims.
            """),
            "Derivation: the reward on the move, as in ex1_mdp.py": mo.md(r"""
            Why compare two forms? The exercise puts the reward on the move, and this notebook puts it in the cell.
            The exercise reads `env.P[s][a]` as a list of `(prob, next_state, reward, done)`.
            There the reward $r(s')$ comes with the move into $s'$, and `done` ends the sum:
            $Q_{\text{ex}}(s,a) = \sum_{s'} P(s' \mid s,a)\,\big(r(s') + \gamma\, V_{\text{ex}}(s')\,[s' \text{ free}]\big)$.
            Define $U(s) = r(s) + \gamma V_{\text{ex}}(s)$ in a free cell, and $U(s) = r(s)$ in a terminal cell.
            Then $U$ solves the equation of this notebook with $R = r$.
            For $\gamma < 1$ that equation has only one solution, so $U = V$.
            So $V(s) = R(s) + \gamma\, V_{\text{ex}}(s)$ and $Q(s,a) = R(s) + \gamma\, Q_{\text{ex}}(s,a)$ in every free cell.
            For $\gamma > 0$ both forms give the same order of moves, so the same policy.
            At $\gamma = 0$ the $R(s)$ form ties all moves, but the reward-on-move form still avoids the cliff.
            The tests `test_reward_on_the_move_gives_the_same_q_values` and `test_zero_discount_separates_the_two_forms` check this.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _gamma, _moves, _pay = 0.95, 100, -1.0
    _h = horizon(_gamma)
    _g_grid, _slip = 0.9, 0.01
    _safe = solve_cliff_world(_g_grid, -1.0, -100.0, _slip)
    _world = _safe["world"]
    _rows = free_rows_to_cliff(_world, _safe["path"])
    _extra = len(_safe["path"]) - 1 - fewest_moves(_world)
    _v_safe = float(_safe["run"]["v"][_world["start"]])
    _v_edge = edge_walk_value(_g_grid, -1.0, -100.0, _slip)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot stands ${_moves}$ sure moves from its goal, with the discount $\gamma = {_gamma}$.
            Every cell on the way pays $R = {_pay:.0f}$, the start and the goal too.
            Estimate the value of the start without a calculator, and explain the estimate with the word horizon.
            At slip ${_slip}$ the robot of section 3 keeps {_rows} free row{'s' if _rows != 1 else ''} between itself and the cliff.
            Explain why, with the words expected value and max. Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The horizon is $1/(1-\gamma) = {_h:.0f}$ steps. The goal lies about ${_moves / _h:.0f}$ horizons away.
                    Its weight $\gamma^{{{_moves}}} = {1 - share_of_first_steps(_gamma, _moves):.4f}$ is tiny.
                    So the robot sees an endless stream of $R = {_pay:.0f}$: $V \approx R/(1-\gamma) = {_pay * _h:.0f}$.
                    The exact value counts ${_moves + 1}$ payments, from the start to the goal:
                    $R\,(1-\gamma^{{{_moves + 1}}})/(1-\gamma) = {path_value(_pay, _gamma, _moves):.2f}$.

                    Next to the cliff, a move east slips into the cliff with the chance $\text{{slip}}/3 = {_slip / 3:.4f}$.
                    That risk lowers the expected value of every move along the edge.
                    The max of the Bellman equation picks the move with the larger expected value.
                    The walk along the edge is worth $V(\text{{start}}) = {_v_edge:.2f}$.
                    The detour costs {_extra} more moves but is worth ${_v_safe:.2f}$, so the max takes it.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the first part did not come, reread section 2 and the derivation of the geometric series.
            If the second part did not come, reread sections 1 and 3.
            Then read Sutton and Barto (2018), sections 3.3 and 3.6, or *AIMA* 3rd edition, sections 17.1 and 17.2.
            For skills that run many control steps, read Stage 4 of [`integrations/dimos/README.md`](../../integrations/dimos/README.md).
            There a scripted agent calls pick and place twice, because the first place misses.
            Each result reports how long its skill ran. A retry makes the length of a skill random.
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
