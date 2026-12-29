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
def ba_blocks(n_poses, n_landmarks, sightings, seed=0):
    """A random linearized bundle adjustment: each landmark is seen by `sightings` distinct poses.

    Each sighting is one stereo factor with a 3 x 6 pose Jacobian and a 3 x 3 landmark Jacobian (seeded normal numbers).
    A prior on pose 0 fixes the gauge. Returns the blocks Hpp (6N x 6N), Hpl (6N x 3M), Hll (M, 3, 3), bp, bl.
    """
    rng = np.random.default_rng(seed)
    k = min(sightings, n_poses)
    Hpp = np.eye(6 * n_poses) * 1e-6
    Hpp[:6, :6] += np.eye(6)
    Hpl = np.zeros((6 * n_poses, 3 * n_landmarks))
    Hll = np.zeros((n_landmarks, 3, 3))
    bp = np.zeros(6 * n_poses)
    bl = np.zeros((n_landmarks, 3))
    for j in range(n_landmarks):
        for i in rng.choice(n_poses, k, replace=False):
            Jp, Jl, r = rng.normal(size=(3, 6)), rng.normal(size=(3, 3)), rng.normal(size=3)
            p = slice(6 * i, 6 * i + 6)
            Hpp[p, p] += Jp.T @ Jp
            Hpl[p, 3 * j:3 * j + 3] += Jp.T @ Jl
            Hll[j] += Jl.T @ Jl
            bp[p] += Jp.T @ r
            bl[j] += Jl.T @ r
    return Hpp, Hpl, Hll, bp, bl


@app.function
def full_matrix(Hpp, Hpl, Hll):
    """The whole H, poses first, then landmarks: the landmark block is block diagonal."""
    m = len(Hll)
    Hl = np.zeros((3 * m, 3 * m))
    for j in range(m):
        Hl[3 * j:3 * j + 3, 3 * j:3 * j + 3] = Hll[j]
    return np.block([[Hpp, Hpl], [Hpl.T, Hl]])


@app.function
def schur_solve(Hpp, Hpl, Hll, bp, bl):
    """Solve H dx = -b by eliminating the landmarks first (Triggs et al. 2000, section 6.1).

    S = Hpp - Hpl Hll^-1 Hlp and g = bp - Hpl Hll^-1 bl; S dp = -g; then each landmark: dl = Hll^-1 (-bl - Hlp dp).
    Returns dp, dl and S.
    """
    n, m = Hpp.shape[0], len(Hll)
    Dinv = np.linalg.inv(Hll)                                  # one 3 x 3 inverse per landmark
    Y = np.einsum("pjc,jcd->pjd", Hpl.reshape(n, m, 3), Dinv).reshape(n, 3 * m)
    S = Hpp - Y @ Hpl.T
    g = bp - Y @ bl.reshape(-1)
    dp = np.linalg.solve(S, -g)
    rhs = -bl - (Hpl.T @ dp).reshape(m, 3)
    dl = np.einsum("jcd,jd->jc", Dinv, rhs)
    return dp, dl, S


@app.function
def multiply_adds(n_poses, n_landmarks, sightings):
    """Rough operation counts. Dense Cholesky of H: (6N + 3M)^3 / 3. Schur: per landmark a 3 x 3 inverse (27),
    k blocks Hpl Hll^-1 (108 k) and k^2 pose blocks of S (216 k^2), then the Cholesky of S, (6N)^3 / 3."""
    k = min(sightings, n_poses)
    dense = (6 * n_poses + 3 * n_landmarks) ** 3 / 3.0
    landmark_part = n_landmarks * (27 + 108 * k + 216 * k * k)
    pose_part = (6 * n_poses) ** 3 / 3.0
    return {"dense": dense, "landmarks": landmark_part, "poses": pose_part, "schur": landmark_part + pose_part}


@app.function
def toy_factors(t_max, track=3, prior_var=1e-6):
    """Factors of the 1-D toy up to frame t_max: (first var, second var or -1, coefficient of the second, kind).

    Variables: pose k has index k, landmark j has index t_max + 1 + j. Kinds: 0 prior on pose 0, 1 odometry
    x_{k+1} - x_k (variance q), 2 sighting l_j - x_k of landmark j from pose k, for k = j ... j + track - 1 (variance r).
    """
    rows = [(0, -1, 0.0, 0)]
    rows += [(k + 1, k, -1.0, 1) for k in range(t_max)]
    rows += [(t_max + 1 + j, k, -1.0, 2) for j in range(t_max + 1) for k in range(j, min(j + track, t_max + 1))]
    return np.array(rows, dtype=float), prior_var


@app.function
def information(rows, variances, n):
    """Information matrix sum a a^T / var over the factor rows (first coefficient +1, second as given)."""
    L = np.zeros((n, n))
    i, j, c = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2]
    np.add.at(L, (i, i), 1.0 / variances)
    two = j >= 0
    np.add.at(L, (j[two], j[two]), c[two] ** 2 / variances[two])
    np.add.at(L, (i[two], j[two]), c[two] / variances[two])
    np.add.at(L, (j[two], i[two]), c[two] / variances[two])
    return L


@app.function
def window_study(q, r, window, t_max=40, track=3):
    """Standard deviation of the newest pose x_t, t = 0 ... t_max, in four ways.

    batch        all factors up to t (the truth of this linear Gaussian toy)
    marginalize  a window of `window` poses; older poses and unseen landmarks are eliminated into a prior
                 with the Schur complement at every step
    fix          a window whose oldest pose is held fixed; factors of older poses are dropped
    pose prior   a window whose oldest pose gets its variance from the old factors, without its ties to landmarks
    """
    rows, prior_var = toy_factors(t_max, track)
    kind = rows[:, 3].astype(int)
    var_of = np.where(kind == 0, prior_var, np.where(kind == 1, q, r))
    n = 2 * (t_max + 1)
    first, second = rows[:, 0].astype(int), rows[:, 1].astype(int)
    lm = t_max + 1

    def pose_of(row):          # the pose index of a factor row: max pose it touches
        return np.where(kind == 1, first, np.where(kind == 2, second, 0))

    newest_pose = pose_of(rows)
    out = {"batch": [], "marginalize": [], "fix": [], "pose prior": []}
    # Sliding marginalization: keep the information over the live variables, add the new factors, eliminate.
    live = [0]
    L_w = np.array([[1.0 / prior_var]])
    for t in range(t_max + 1):
        active = list(range(t + 1)) + [lm + j for j in range(t + 1)]
        # the batch at time t uses only the factors whose newest pose is at most t
        sel = newest_pose <= t
        L_t = information(rows[sel], var_of[sel], n)[np.ix_(active, active)]
        C = np.linalg.inv(L_t)
        out["batch"].append(math.sqrt(C[t, t]))
        oldest = max(0, t - window + 1)
        win_lms = [lm + j for j in range(max(0, oldest - track + 1), t + 1)]
        # marginalization, one step: add the factors of frame t, then eliminate what leaves the window
        new = [v for v in [t, lm + t] if v not in live]
        if t == 0:
            new = [lm + 0]
        idx_old = len(live)
        live = live + new
        grow = np.zeros((len(live), len(live)))
        grow[:idx_old, :idx_old] = L_w
        L_w = grow
        f_t = newest_pose == t if t > 0 else (newest_pose == 0) & (kind != 0)
        L_new = information(rows[f_t], var_of[f_t], n)[np.ix_(live, live)]
        L_w = L_w + L_new
        keep = [v for v in live if (v < lm and v >= oldest) or v in win_lms]
        drop = [v for v in live if v not in keep]
        if drop:
            ki = [live.index(v) for v in keep]
            di = [live.index(v) for v in drop]
            A, B, D = L_w[np.ix_(ki, ki)], L_w[np.ix_(ki, di)], L_w[np.ix_(di, di)]
            L_w = A - B @ np.linalg.solve(D, B.T)
            live = keep
        Cw = np.linalg.inv(L_w)
        out["marginalize"].append(math.sqrt(Cw[live.index(t), live.index(t)]))
        # the window factors: every variable of the factor is a window pose or a window landmark
        win = set(range(oldest, t + 1)) | set(win_lms)
        in_win = sel & np.isin(first, list(win)) & ((second < 0) | np.isin(second, list(win)))
        if oldest > 0:
            in_win &= kind != 0
        L_win = information(rows[in_win], var_of[in_win], n)
        # fix: the oldest pose is a constant, so its row and column leave the system
        free = [v for v in sorted(win) if v != oldest] if oldest > 0 else [v for v in sorted(win) if v != 0]
        if t == 0:
            out["fix"].append(0.0)
        else:
            Cf = np.linalg.inv(L_win[np.ix_(free, free)])
            out["fix"].append(math.sqrt(Cf[free.index(t), free.index(t)]))
        # pose prior: the oldest pose keeps its variance from the old factors, nothing else of the past
        if oldest == 0:
            out["pose prior"].append(out["batch"][-1])
        else:
            old = sel & ~in_win
            touched = sorted(set(first[old]) | set(second[old][second[old] >= 0]) | {oldest})
            L_old = information(rows[old], var_of[old], n)[np.ix_(touched, touched)]
            var_oldest = np.linalg.inv(L_old)[touched.index(oldest), touched.index(oldest)]
            wv = sorted(win)
            L_p = L_win[np.ix_(wv, wv)].copy()
            L_p[wv.index(oldest), wv.index(oldest)] += 1.0 / var_oldest
            Cp = np.linalg.inv(L_p)
            out["pose prior"].append(math.sqrt(Cp[wv.index(t), wv.index(t)]))
    return {k: np.array(v) for k, v in out.items()}


@app.function
def huber_weight(s, k):
    """IRLS weight of the Huber kernel on a whitened residual norm s: 1 up to k, k / s beyond."""
    s = np.asarray(s, dtype=float)
    return np.where(s <= k, 1.0, k / np.maximum(s, 1e-12))


@app.function
def huber_cost(s, k):
    """Huber cost: s^2 / 2 up to k, k s - k^2 / 2 beyond."""
    s = np.asarray(s, dtype=float)
    return np.where(s <= k, 0.5 * s * s, k * s - 0.5 * k * k)


@app.function
def huber_efficiency(k):
    """Asymptotic efficiency of the Huber location estimate for N(0, 1) data: (2 Phi(k) - 1)^2 / E[psi^2]."""
    Phi = 0.5 * (1.0 + math.erf(k / math.sqrt(2.0)))
    phi = math.exp(-0.5 * k * k) / math.sqrt(2.0 * math.pi)
    inside = 2.0 * Phi - 1.0
    e_psi2 = inside - 2.0 * k * phi + 2.0 * k * k * (1.0 - Phi)
    return inside * inside / e_psi2


@app.function
def huber_location(x, k, iterations=30):
    """IRLS for a location with unit noise: weights from huber_weight, start at the median. Works on the last axis."""
    x = np.asarray(x, dtype=float)
    m = np.median(x, axis=-1, keepdims=True)
    for _ in range(iterations):
        w = huber_weight(np.abs(x - m), k)
        m = (w * x).sum(axis=-1, keepdims=True) / w.sum(axis=-1, keepdims=True)
    return m[..., 0]


@app.function
def contaminated(share, offset, n=400, seed=7):
    """n seeded N(0, 1) residuals; the first round(share n) of them are moved to offset + N(0, 1)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    x[: int(round(share * n))] += offset
    return x


@app.function
def latex_sci(x, digits=1):
    """A number as LaTeX in scientific form, for example 1.3 x 10^9; exactly 0 as 0."""
    if x == 0.0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10.0**e:.{digits}f} \\times 10^{{{e}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why can bundle adjustment eliminate the landmarks cheaply?",
         "A stereo factor touches one pose and one landmark, so the landmark block of H is block diagonal: one 3 x 3 "
         "inverse per landmark."),
        ("Write the Schur complement that removes the landmarks.",
         "S = Hpp - Hpl ${H_{ll}}^{-1}$ Hlp, g = bp - Hpl ${H_{ll}}^{-1}$ bl. Solve S dp = -g, then dl = ${H_{ll}}^{-1}$ (-bl - Hlp dp)."),
        ("How large is the reduced system of a window with N poses?",
         "6N x 6N, however many landmarks there are."),
        ("What does marginalization keep when a frame leaves the window?",
         "Its information, as a prior on the variables that stay: the Schur complement of the old block."),
        ("Why does a window that fixes its oldest pose report too small a variance?",
         "It treats the oldest pose as exact and forgets the uncertainty it carries from all frames before."),
        ("What does twin_vo's Huber kernel with k = 1.345 do to a residual of 10 k?",
         "IRLS gives it the weight k / s = 0.1, so its pull stays at k. On clean Gaussian data the estimate keeps "
         "95 % efficiency."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Gauss-Newton: H dx = -b",
         "A Gauss-Newton step solves H dx = -b, with H the sum of $J^{\\top}$ J and b the sum of $J^{\\top}$ r over the factors."),
        ("T2", "A factor fills only its blocks",
         "A factor adds $J^{\\top}$ J only to the blocks of H that belong to the variables it touches."),
        ("T3", "Schur complement eliminates a block",
         "Eliminating an invertible block D with S = A - B $D^{-1}$ $B^{\\top}$ leaves the solution of the other variables "
         "unchanged, and $S^{-1}$ is their block of the inverse of the whole matrix."),
        ("T4", "Huber cost: slope at most k",
         "The Huber cost is $s^{2}$/2 up to k and k s - $k^{2}$/2 beyond it, so its slope never exceeds k."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Landmark block is block diagonal", ["T1", "T2"]),
        ("S", "Eliminate landmarks, then solve poses", ["L", "T3"]),
        ("M", "Old frames become a prior", ["T3"]),
        ("F", "Fixing the anchor claims too much", ["M"]),
        ("H", "Huber bounds the outlier pull", ["T4"]),
        ("G", "A window that forgets safely", ["S", "F", "H"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "You shift every pose of a pose graph by the same amount. Which edge errors change?",
         "None of them", ["All of them", "Only the loop closures", "Only the first edge"],
         "Edges see only pose differences, so a common shift changes no error. This is the gauge freedom that a "
         "prior on one pose removes. If this was new, read [pose graph](11_pose_graph.py), section 1."),
        ("footing", "A residual r has the Jacobian J. Which system does one Gauss-Newton step solve?",
         "Jᵀ J dx = -Jᵀ r", ["Jᵀ J dx = Jᵀ r", "J Jᵀ dx = -Jᵀ r", "J dx = -r"],
         "Set the gradient of |r + J dx|${}^{2}$ to zero: $J^{\\top}$ (r + J dx) = 0. If this was new, read "
         "[least squares](../foundations/07_least_squares.py), section 2."),
        ("footing", "A Gaussian over (x1, x2) has covariance S and information L = $S^{-1}$. What is the variance of x1 alone?",
         "The (1, 1) entry of S", ["One over the (1, 1) entry of L", "The (1, 1) entry of L", "The sum of the first row of S"],
         "Marginals read the covariance. One over L11 is the variance of x1 when x2 is known: that is conditioning. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 2."),
        (1, "A window has 10 poses and 500 landmarks. How large is the system after the landmarks are eliminated?",
         "60 x 60", ["1560 x 1560", "1500 x 1500", "30 x 30"],
         "Each pose has 6 numbers, so S is 6N x 6N = 60 x 60. 1560 is the size of the whole H; 1500 is the landmark block."),
        (1, "Each landmark is seen by 4 poses. How many 6 x 6 blocks of S can one landmark fill?",
         "16", ["4", "10", "8"],
         "Its term Hpl ${H_{ll}}^{-1}$ Hlp couples every ordered pair of its 4 poses: 4 x 4 = 16 blocks. The answer 4 counts "
         "only the diagonal blocks; 10 counts each symmetric pair once."),
        (2, "A window holds its oldest pose fixed. After many frames, what does it report for the newest pose?",
         "A smaller variance than the truth", ["The same variance as the truth", "A larger variance than the truth"],
         "Fixing treats the oldest pose as exact. The drift it collected from all earlier frames disappears."),
        (2, "What does marginalization keep that fixing the oldest pose loses?",
         "The uncertainty of the old poses", ["The sightings inside the window", "The rotation of the newest pose",
                                              "The number of the landmarks"],
         "The Schur complement leaves the information of the old frames as a prior. Fixing replaces it with certainty."),
        (3, "k = 1.345 and a residual of 13.45 px. What weight does IRLS give it?",
         "0.1", ["1", "0.01", "0"],
         "Beyond k the weight is k / s = 1.345 / 13.45 = 0.1. The answer 0.01 squares the ratio, as a quadratic cost would."),
        (3, "The data are clean Gaussian. How much efficiency does the Huber estimate with k = 1.345 keep?",
         "about 95 %", ["100 %", "about 64 %", "about 50 %"],
         "The closed form gives 0.950. 64 % is the efficiency of the median, 2 / pi."),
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
def test_schur_solve_equals_the_dense_solve():
    # A seeded random problem; numpy's dense solve of the whole H is the independent side. Deterministic.
    for n, m, k in [(3, 20, 2), (6, 60, 4), (8, 40, 8)]:
        Hpp, Hpl, Hll, bp, bl = ba_blocks(n, m, k, seed=n + m)
        dp, dl, _ = schur_solve(Hpp, Hpl, Hll, bp, bl)
        dense = np.linalg.solve(full_matrix(Hpp, Hpl, Hll), -np.concatenate([bp, bl.ravel()]))
        assert np.allclose(np.concatenate([dp, dl.ravel()]), dense, atol=1e-8)


@app.function
def test_inverse_of_the_schur_complement_is_the_pose_block_of_the_inverse():
    # T3, second half: S^-1 equals the pose block of H^-1. Deterministic.
    Hpp, Hpl, Hll, bp, bl = ba_blocks(4, 30, 3, seed=11)
    _, _, S = schur_solve(Hpp, Hpl, Hll, bp, bl)
    assert np.allclose(np.linalg.inv(S), np.linalg.inv(full_matrix(Hpp, Hpl, Hll))[:24, :24], atol=1e-8)


@app.function
def test_schur_fills_k_squared_blocks():
    # One landmark seen by k poses fills k^2 of the 6 x 6 blocks of S (the pose prior on pose 0 aside). Deterministic.
    for k in (1, 3, 5):
        Hpp, Hpl, Hll, bp, bl = ba_blocks(6, 1, k, seed=k)
        _, _, S = schur_solve(Hpp, Hpl, Hll, bp, bl)
        fill = S - Hpp
        blocks = sum(np.abs(fill[6 * a:6 * a + 6, 6 * b:6 * b + 6]).max() > 1e-12 for a in range(6) for b in range(6))
        assert blocks == k * k


@app.function
def test_marginalization_is_exact_and_fixing_is_overconfident():
    # Linear Gaussian toy over a grid that covers the widget's range. The batch solve is the independent side.
    # Marginalization matches it to round-off; fixing never reports more and reports less once the window slides;
    # the pose prior alone never reports less. Deterministic: false-failure probability 0.
    for q in (0.0005, 0.01, 0.05):
        for r in (0.0005, 0.01, 0.05):
            for window in (2, 5, 10, 20):
                st = window_study(q, r, window, t_max=30)
                assert np.abs(st["marginalize"] - st["batch"]).max() < 1e-9
                assert np.all(st["fix"] <= st["batch"] + 1e-12)
                assert st["fix"][-1] < st["batch"][-1]
                assert np.all(st["pose prior"] >= st["batch"] - 1e-12)


@app.function
def test_huber_weight_is_the_slope_over_the_residual():
    # IRLS weight w(s) = rho'(s) / s; central differences of the cost (truncation error zero for a quadratic piece).
    s = np.linspace(0.05, 6.0, 120)
    h = 1e-6
    slope = (huber_cost(s + h, 1.345) - huber_cost(s - h, 1.345)) / (2 * h)
    assert np.allclose(huber_weight(s, 1.345), slope / s, atol=1e-6)
    assert slope.max() <= 1.345 + 1e-6


@app.function
def test_huber_efficiency_closed_form_and_monte_carlo():
    # Independent side 1: E[psi'] and E[psi^2] by the trapezoid rule on a fine grid (error below 1e-9).
    # Independent side 2: 4000 seeded samples of 200 N(0, 1) values; var(mean) / var(Huber). Five seeds gave a spread
    # of 0.008, so a tolerance of 0.05 (6 spreads) fails a correct formula with p < 1e-8 for a random seed.
    k = 1.345
    x = np.linspace(-12.0, 12.0, 480_001)
    dens = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    psi = np.clip(x, -k, k)
    e_slope = np.trapezoid(dens * (np.abs(x) <= k), x)
    e_psi2 = np.trapezoid(dens * psi * psi, x)
    assert abs(e_slope**2 / e_psi2 - huber_efficiency(k)) < 1e-6
    assert abs(huber_efficiency(k) - 0.95) < 0.001
    data = np.random.default_rng(3).normal(size=(4000, 200))
    ratio = data.mean(axis=1).var() / huber_location(data, k).var()
    assert abs(ratio - huber_efficiency(k)) < 0.05


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Deterministic: false-failure probability 0.
    assert 6 * 10 == 60 and 6 * 10 + 3 * 500 == 1560
    Hpp, Hpl, Hll, bp, bl = ba_blocks(4, 1, 4, seed=1)
    fill = schur_solve(Hpp, Hpl, Hll, bp, bl)[2] - Hpp
    assert sum(np.abs(fill[6 * a:6 * a + 6, 6 * b:6 * b + 6]).max() > 1e-12 for a in range(4) for b in range(4)) == 16
    assert abs(float(huber_weight(13.45, 1.345)) - 0.1) < 1e-12
    assert round(100 * huber_efficiency(1.345)) == 95 and round(100 * 2 / math.pi) == 64
    S = np.array([[2.0, 0.8], [0.8, 1.0]])
    assert abs(1.0 / np.linalg.inv(S)[0, 0] - S[0, 0]) > 0.5          # the trap: conditioning, not the marginal
    st = window_study(0.01, 0.01, 10, t_max=30)
    assert st["fix"][-1] < st["batch"][-1]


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
    mo.md(r"""
    # Sliding-window bundle adjustment: Schur complement and marginalization

    A stereo VO refines its newest pose with the last few frames and the landmarks they see.
    It must do this at every frame, in real time. So it keeps a window and forgets older frames.
    This notebook shows three things. The solve stays small. The window forgets without losing what old frames taught.
    And one bad match cannot pull the window away.

    | Where this idea lives in the repository | File |
    |---|---|
    | Stereo VO lesson: twin_vo next to cuVSLAM | [`integrations/stereo_vo/README.md`](../../integrations/stereo_vo/README.md) |
    | Our window in NumPy, with the Schur solve | [`integrations/stereo_vo/numpy_vo/window_ba.py`](../../integrations/stereo_vo/numpy_vo/window_ba.py) |
    | Gauss-Newton on a pose graph | [`robotics/11_pose_graph.py`](11_pose_graph.py) |
    | Least squares and the normal equations | [`foundations/07_least_squares.py`](../foundations/07_least_squares.py) |

    The window of twin_vo is
    [`sliding_window_ba.cpp`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/backend/sliding_window_ba.cpp#L19-L35)
    (MIT): GTSAM's fixed-lag smoother over the last 10 frames, one stereo factor per sighting.
    Notation: $N$ poses with 6 numbers each, $M$ landmarks with 3 numbers each, $k$ sightings per landmark.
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
    ## 1. Solve the poses first: the Schur complement

    One Gauss-Newton step solves $H\,dx = -b$ (T1). A window of 10 poses and 500 landmarks has 1560 unknowns.
    A dense solve of that size takes about $1.3 \times 10^9$ multiply-adds at every frame. Is there structure to use?
    A stereo factor touches one pose and one landmark, and fills only their blocks (T2).
    So no factor ties two landmarks: the landmark block $H_{ll}$ is block diagonal, one $3 \times 3$ block each.
    Eliminate the landmarks first (T3). What stays is a system over the poses only:
    $S = H_{pp} - H_{pl} H_{ll}^{-1} H_{lp}$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    schur_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"N &= \note{nn}{\tangle{N}}\ \text{poses},\ \ M = \note{mm}{\tangle{M}}\ \text{landmarks} \\"
                r"S &= H_{pp} - H_{pl}\, H_{ll}^{-1} H_{lp} \\"
                r"k &= \note{kk}{\tangle{k}}\ \text{sightings per landmark}"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 10, "min_value": 2, "max_value": 40, "step": 1, "digits": 0, "color": STATE},
                "M": {"value": 500, "min_value": 10, "max_value": 3000, "step": 10, "digits": 0, "color": STATE},
                "k": {"value": 4, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "nn": "poses in the window",
                "mm": "landmarks the window sees",
                "kk": "poses that see one landmark",
            },
            theme="light",
        )
    )
    return (schur_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, schur_widget):
    _N, _M, _k = int(schur_widget.values["N"]), int(schur_widget.values["M"]), int(schur_widget.values["k"])
    ops = multiply_adds(_N, _M, _k)
    # The live check stays at 96 unknowns or fewer: a dense solve of that size is instant on any machine.
    _n_s, _m_s = min(_N, 4), min(_M, 24)
    _blocks = ba_blocks(_n_s, _m_s, min(_k, _n_s), seed=_N + _M + _k)
    _dp, _dl, _ = schur_solve(*_blocks)
    _dense = np.linalg.solve(full_matrix(*_blocks[:3]), -np.concatenate([_blocks[3], _blocks[4].ravel()]))
    agree = float(np.abs(np.concatenate([_dp, _dl.ravel()]) - _dense).max())
    _rows = [{"part": "dense solve of H", "ops": ops["dense"]},
             {"part": "Schur: landmark terms", "ops": ops["landmarks"]},
             {"part": "Schur: solve of S", "ops": ops["poses"]}]
    ops_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 150,
            x: { type: "log", grid: true, label: "multiply-adds (log scale)", domain: [1000, top] },
            y: { label: null },
            marks: [
                Plot.barX(rows, { y: "part", x1: 1000, x2: "ops",
                                  fill: (d) => d.part.startsWith("dense") ? "#444444" : "#246bce" }),
            ],
        })
        """,
        variables={"rows": _rows, "top": 3.0 * max(r["ops"] for r in _rows)},
        width=620,
        height=200,
    )
    mo.vstack(
        [
            schur_widget,
            ops_plot,
            mo.md(
                rf"""
                The whole $H$ has ${6 * _N + 3 * _M}$ unknowns; $S$ has ${6 * _N}$.
                The dense solve takes about ${latex_sci(ops["dense"])}$ multiply-adds,
                the Schur route ${latex_sci(ops["schur"])}$: ${ops["dense"] / ops["schur"]:.0f}$ times fewer.
                A seeded problem with {_n_s} poses and {_m_s} landmarks solved both ways agrees to ${latex_sci(agree)}$.
                Gray: the dense solve. Blue: the two parts of the Schur route.
                """
            ),
        ],
        gap=0.6,
    )
    return agree, ops


@app.cell(hide_code=True)
def _(mo, ops, schur_widget):
    _N, _M, _k = int(schur_widget.values["N"]), int(schur_widget.values["M"]), int(schur_widget.values["k"])
    mo.md(rf"""
    **Analogy.** A teacher marks each pupil's sheet alone first. Only the class result needs everyone together.

    **Do.** Predict first, then drag to check:

    1. Double $M$. How does each bar change?
    2. Raise $k$ from 2 to 8. Which bar grows, and how fast?
    3. Raise $N$ to 40. When does the solve of $S$ start to matter?

    **Observe.** The landmark terms cost ${latex_sci(ops["landmarks"])}$, linear in $M$ and quadratic in $k$.
    The solve of $S$ costs ${latex_sci(ops["poses"])}$, cubic in $N$ but free of $M$.
    The landmark part dominates while ${_M}\,(216 \cdot {_k}^2)$ exceeds $(6 \cdot {_N})^3/3$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_schur = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_schur])
    return (check_schur,)


@app.cell(hide_code=True)
def _(check_schur, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_schur.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Forget old frames: marginalize, do not fix

    The window must drop frames, or the problem grows without end. But old frames know where the window started.
    The Schur complement of section 1 also answers this (T3): eliminate the old poses and keep $S$ as a prior.
    That is marginalization. Our NumPy VO does something simpler: it holds the oldest pose fixed.
    How much does that change? A 1-D toy answers exactly. Poses sit on a line, with odometry of variance $q$.
    Each landmark is seen from 3 frames, with variance $r$. Compare three windows with the batch over all frames.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    window_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\operatorname{var} w &= \note{qq}{\tangle{q}},\ \ \operatorname{var} v = \note{rr}{\tangle{r}} \\"
                r"x_{k+1} - x_k &= u_k + w,\ \ z_{jk} = l_j - x_k + v \\"
                r"\text{window} &= \note{ll}{\tangle{L}}\ \text{poses}"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 0.01, "min_value": 0.0005, "max_value": 0.05, "step": 0.0005, "digits": 4,
                      "color": UNCERTAINTY},
                "r": {"value": 0.01, "min_value": 0.0005, "max_value": 0.05, "step": 0.0005, "digits": 4,
                      "color": UNCERTAINTY},
                "L": {"value": 10, "min_value": 2, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "qq": "odometry noise per step, m squared",
                "rr": "noise of one landmark sighting",
                "ll": "poses kept in the window",
            },
            theme="light",
        )
    )
    return (window_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, window_widget):
    _q, _r, _L = window_widget.values["q"], window_widget.values["r"], int(window_widget.values["L"])
    study = window_study(_q, _r, _L, t_max=30)
    _rows = []
    for _name in ("batch", "marginalize", "fix", "pose prior"):
        _rows += [{"t": _t, "std": float(_s), "way": _name} for _t, _s in enumerate(study[_name])]
    window_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "std of the newest pose (m)" },
            x: { label: "frame" },
            color: { legend: true, domain: ["batch", "marginalize", "fix", "pose prior"],
                     range: ["#222222", "#246bce", "#b45b1b", "#6f5cbd"] },
            marks: [
                Plot.ruleX([L - 1], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "std", stroke: "way", strokeWidth: 2,
                                  strokeDasharray: (d) => d.way === "marginalize" ? "6,4" : null }),
            ],
        })
        """,
        variables={"rows": _rows, "L": _L},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            window_widget,
            window_plot,
            mo.md(
                rf"""
                At frame 30 the batch says ${study["batch"][-1]:.4f}$ m. Marginalization says
                ${study["marginalize"][-1]:.4f}$ m, the fixed window ${study["fix"][-1]:.4f}$ m,
                the pose prior alone ${study["pose prior"][-1]:.4f}$ m.
                The dashed gray line marks the frame where the window starts to slide.
                Black: batch. Blue dashed: marginalize. Orange: fix. Purple: pose prior.
                """
            ),
        ],
        gap=0.6,
    )
    return (study,)


@app.cell(hide_code=True)
def _(mo, study):
    _gap = float(np.abs(study["marginalize"] - study["batch"]).max())
    mo.md(rf"""
    **Analogy.** A hiker who forgets the first part of the trail still knows how unsure the trail head was.
    Fixing the trail head pretends the hiker started at a surveyed point.

    **Do.** Predict first, then drag to check:

    1. Shrink the window to 2. Which curve moves, and which stays?
    2. Raise $q$. Does the fixed window notice the growing drift?
    3. Make $r$ tiny. Does the pose prior come close to the batch?

    **Observe.** Marginalization differs from the batch by at most ${latex_sci(_gap)}$ m.
    In a linear Gaussian problem it is exact.
    The fixed window claims ${study["batch"][-1] / max(study["fix"][-1], 1e-12):.2f}$ times less spread than the truth.
    The pose prior keeps the right variance of the oldest pose. It drops the ties to the landmarks, so it claims more.
    The VO twin_vo marginalizes, but GTSAM linearizes each prior once and never again
    ([`sliding_window_ba.hpp:44-52`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/include/twin_vo/backend/sliding_window_ba.hpp#L44-L52)).
    A landmark with a stale early depth then fights new sightings.
    So twin_vo retires it when a sighting lands more than `landmark_gate_px` (5 px) away.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_window = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_window])
    return (check_window,)


@app.cell(hide_code=True)
def _(check_window, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_window.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Keep one bad match from pulling the window: the Huber kernel

    The window sums squared residuals. A wrong match 10 px off then costs 100 times as much as a 1 px one.
    RANSAC (notebook 25) still lets some wrong matches pass its threshold. How could the cost resist them?
    Grow it like a square near zero and only linearly beyond $k$ (T4). Then no residual pulls harder than $k$.
    Gauss-Newton handles this cost as a weighted square. Each residual gets the weight $w(s) = \min(1, k/s)$.
    The VO twin_vo puts $k = 1.345$ on the norm of each whitened stereo residual.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    huber_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"w(s) &= \min\big(1,\ \note{kk}{\tangle{k}} / s\big) \\"
                r"\text{bad share} &= \note{ee}{\tangle{eps}},\ \ \text{offset} = \note{dd}{\tangle{D}}\,\sigma"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 1.345, "min_value": 0.2, "max_value": 4.0, "step": 0.005, "digits": 3, "color": MODEL},
                "eps": {"value": 0.1, "min_value": 0.0, "max_value": 0.4, "step": 0.01, "digits": 2, "color": WEIGHT},
                "D": {"value": 8.0, "min_value": 2.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={
                "kk": "Huber threshold, in sigma",
                "ee": "share of wrong residuals",
                "dd": "where the wrong ones sit",
            },
            theme="light",
        )
    )
    return (huber_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, huber_widget, mo):
    _k, _eps, _D = huber_widget.values["k"], huber_widget.values["eps"], huber_widget.values["D"]
    _s = np.linspace(0.0, 6.0, 121)
    _cost_rows = ([{"s": float(a), "c": float(0.5 * a * a), "cost": "square"} for a in _s] +
                  [{"s": float(a), "c": float(c), "cost": "Huber"} for a, c in zip(_s, huber_cost(_s, _k))])
    cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "cost", domain: [0, 18] },
            x: { label: "residual s (sigma)" },
            color: { legend: true, domain: ["square", "Huber"], range: ["#444444", "#6f5cbd"] },
            marks: [
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "s", y: "c", stroke: "cost", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _cost_rows, "k": _k},
        width=300,
        height=260,
    )
    _shares = np.linspace(0.0, 0.4, 41)
    _est_rows = []
    for _e in _shares:
        _x = contaminated(float(_e), _D)
        _est_rows.append({"e": float(_e), "m": float(_x.mean()), "est": "mean"})
        _est_rows.append({"e": float(_e), "m": float(huber_location(_x, _k)), "est": "Huber"})
    sample = contaminated(_eps, _D)
    mean_now, huber_now = float(sample.mean()), float(huber_location(sample, _k))
    est_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { grid: true, label: "estimate (truth 0)" },
            x: { label: "share of wrong residuals" },
            color: { legend: true, domain: ["mean", "Huber"], range: ["#444444", "#6f5cbd"] },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68" }),
                Plot.line(rows, { x: "e", y: "m", stroke: "est", strokeWidth: 2 }),
                Plot.dot(now, { x: "e", y: "m", fill: "#a23b78", r: 5 }),
            ],
        })
        """,
        variables={"rows": _est_rows, "now": [{"e": _eps, "m": mean_now}, {"e": _eps, "m": huber_now}]},
        width=320,
        height=260,
    )
    mo.vstack(
        [
            huber_widget,
            mo.hstack([cost_plot, est_plot], justify="start", gap=1),
            mo.md(
                rf"""
                With {_eps * 100:.0f} % of 400 seeded residuals moved to ${_D:.1f}\,\sigma$, the mean lands at
                ${mean_now:.3f}$ and the Huber estimate at ${huber_now:.3f}$. A residual at ${_D:.1f}\,\sigma$ gets the
                weight ${float(huber_weight(_D, _k)):.3f}$. On clean Gaussian data this $k$ keeps
                ${100 * huber_efficiency(_k):.1f}$ % efficiency. Left: the costs. Right: both estimates against the share.
                """
            ),
        ],
        gap=0.6,
    )
    return huber_now, mean_now


@app.cell(hide_code=True)
def _(huber_now, huber_widget, mean_now, mo):
    _k = huber_widget.values["k"]
    mo.md(rf"""
    **Analogy.** A jury listens to every witness, but a witness who shouts gets no more say than a firm one.

    **Do.** Predict first, then drag to check:

    1. Push the offset to $20\,\sigma$. Which estimate moves, and by how much?
    2. Lower $k$ to 0.3. What happens to the efficiency on clean data?
    3. Raise $k$ to 4. Does the Huber estimate start to behave like the mean?

    **Observe.** The mean is off by ${abs(mean_now):.3f}$; the Huber estimate by ${abs(huber_now):.3f}$.
    A small $k$ resists outliers but wastes clean data: ${100 * huber_efficiency(_k):.1f}$ % efficiency now.
    The value $k = 1.345$ of twin_vo keeps ${100 * huber_efficiency(1.345):.1f}$ %
    ([`sliding_window_ba.cpp:23-26`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/backend/sliding_window_ba.cpp#L23-L26)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_huber = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_huber])
    return (check_huber,)


@app.cell(hide_code=True)
def _(check_huber, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_huber.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Schur complement": mo.md(r"""
            Why split? Write the step with poses first: $H_{pp}\,dp + H_{pl}\,dl = -b_p$ and $H_{lp}\,dp + H_{ll}\,dl = -b_l$.
            Why solve the second row first? $H_{ll}$ is block diagonal (T2), so its inverse is one $3 \times 3$ inverse per landmark.
            The second row gives $dl = H_{ll}^{-1}(-b_l - H_{lp}\,dp)$. Put it into the first row:
            $(H_{pp} - H_{pl} H_{ll}^{-1} H_{lp})\,dp = -(b_p - H_{pl} H_{ll}^{-1} b_l)$, that is $S\,dp = -g$.
            Why is $S$ small? It has one $6 \times 6$ block per pose pair, so it is $6N \times 6N$.
            One landmark seen by $k$ poses adds to $k^2$ of these blocks.
            Triggs et al. (2000), section 6.1, give this reduction; GTSAM and our NumPy window use it
            ([`window_ba.py`](../../integrations/stereo_vo/numpy_vo/window_ba.py), `SlidingWindowBA.solve`).
            The tests `test_schur_solve_equals_the_dense_solve` and `test_schur_fills_k_squared_blocks` check both claims.
            """),
            "Derivation: marginalization is exact, fixing is not": mo.md(r"""
            Why a Schur complement again? Integrate the old variables out of a Gaussian.
            The information over the kept variables is then $S = A - B D^{-1} B^\top$.
            And $S^{-1}$ is their block of the full covariance (T3).
            So a window that carries $S$ as a prior reports the same marginal as the batch, for a linear problem.
            Why does fixing claim too much? It sets the oldest pose to a constant. Its variance, which holds the drift of
            all earlier frames, becomes zero. The newest pose inherits only the drift inside the window.
            Why does the pose prior claim too little? The past also told how the oldest pose and the landmarks move together.
            Dropping that factor removes information, so no variance can shrink.
            After a window restart, twin_vo adds the carried covariance of the anchor back.
            It moves that covariance by the adjoint of the window motion
            ([`sliding_window_ba.cpp:143-147`](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/backend/sliding_window_ba.cpp#L143-L147)).
            The tests `test_inverse_of_the_schur_complement_is_the_pose_block_of_the_inverse` and
            `test_marginalization_is_exact_and_fixing_is_overconfident` check each line.
            """),
            "Derivation: the Huber weight and its efficiency": mo.md(r"""
            Why a weight? Gauss-Newton minimizes squares. The Huber cost $\rho(s)$ has the slope $\psi(s) = \min(s, k)$.
            A square with the weight $w = \psi(s)/s$ has the same slope at the current residual: $w(s) = \min(1, k/s)$.
            Why 1.345? For a location from $\mathcal N(0, 1)$ data, the variance of the estimate is
            $E[\psi^2] / E[\psi']^2$ against 1 for the mean. With $E[\psi'] = 2\Phi(k) - 1$ and
            $E[\psi^2] = (2\Phi(k) - 1) - 2k\varphi(k) + 2k^2(1 - \Phi(k))$, the efficiency at $k = 1.345$ is 0.950.
            The tests `test_huber_weight_is_the_slope_over_the_residual` and
            `test_huber_efficiency_closed_form_and_monte_carlo` check both steps.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _ops = multiply_adds(10, 500, 4)
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** twin_vo keeps 10 poses. Say it sees 500 landmarks, each from 4 poses.
            Which system does it solve, and why is the result not overconfident like a fixed window?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"It eliminates the landmarks and solves a $60 \times 60$ system $S$: about ${latex_sci(_ops['schur'])}$ "
                rf"multiply-adds against ${latex_sci(_ops['dense'])}$ for the dense solve. "
                "When a frame leaves, its information stays as a Schur-complement prior, so the drift of the past is kept.")}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the first two derivations.
            Then read lessons 0009 and 0011 of the twin_vo course, and Triggs et al. (2000), section 6.1.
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
