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
def setting():
    """The fixed numbers of the experiment: time step (s), steps, jump step, start mass (kg), friction (N s/m)."""
    return {"dt": 0.01, "n": 600, "jump": 300, "m0": 4.0, "b": 2.0}


@app.function
def regressors(amp):
    """The cart moves with v = amp sin(2 pi t), so a = 2 pi amp cos(2 pi t). Returns t and rows c_k = (a_k, v_k)."""
    s = setting()
    t = np.arange(s["n"]) * s["dt"]
    v = amp * np.sin(2.0 * math.pi * t)
    a = 2.0 * math.pi * amp * np.cos(2.0 * math.pi * t)
    return t, np.column_stack([a, v])


@app.function
def true_params(dm):
    """Rows x_k = (m_k, b): the mass grows by dm (kg) at the jump step, when the arm picks up a box."""
    s = setting()
    m = np.where(np.arange(s["n"]) >= s["jump"], s["m0"] + dm, s["m0"])
    return np.column_stack([m, np.full(s["n"], s["b"])])


@app.function
def forces(C, X, sigma, seed=0):
    """F_k = c_k^T x_k + e_k with e_k ~ N(0, sigma^2), seeded."""
    return np.sum(C * X, axis=1) + np.random.default_rng(seed).normal(0.0, sigma, len(C))


@app.function
def rls(C, y, lam=1.0, k0=2, symmetrize=True):
    """Recursive least squares with forgetting factor lam, in the covariance form. Returns (estimates, P matrices).

    Start: the weighted batch solution of the first k0 rows (Proposition 3.92 of the ROB 501 textbook starts so).
    Step: K = P c / (lam + c^T P c), x <- x + K (y - c^T x), P <- (P - K c^T P) / lam.
    Rounding makes P slightly asymmetric, and the division by lam < 1 grows that part at every step.
    symmetrize=True keeps P = (P + P^T) / 2 after each step.
    """
    w = lam ** np.arange(k0 - 1, -1, -1.0)
    Q = (C[:k0].T * w) @ C[:k0]
    P = np.linalg.inv(Q)
    x = P @ ((C[:k0].T * w) @ y[:k0])
    xs, Ps = [x.copy()] * k0, [P.copy()] * k0
    for k in range(k0, len(y)):
        c = C[k]
        Pc = P @ c
        K = Pc / (lam + c @ Pc)
        x = x + K * (y[k] - c @ x)
        P = (P - np.outer(K, Pc)) / lam
        if symmetrize:
            P = 0.5 * (P + P.T)
        xs.append(x.copy())
        Ps.append(P.copy())
    return np.array(xs), np.array(Ps)


@app.function
def rls_many(C, Y, lams, k0=2):
    """rls for many runs at once: Y has shape (B, n), lams shape (B,). Returns the estimates, shape (B, n, 2)."""
    Y, lams = np.asarray(Y, dtype=float), np.asarray(lams, dtype=float)
    w = lams[:, None] ** np.arange(k0 - 1, -1, -1.0)[None, :]
    P = np.linalg.inv(np.einsum("bk,ki,kj->bij", w, C[:k0], C[:k0]))
    x = np.einsum("bij,bj->bi", P, np.einsum("bk,ki,bk->bi", w, C[:k0], Y[:, :k0]))
    out = np.empty((len(lams), len(C), 2))
    out[:, :k0] = x[:, None, :]
    for k in range(k0, len(C)):
        c = C[k]
        Pc = P @ c
        K = Pc / (lams + Pc @ c)[:, None]
        x = x + K * (Y[:, k] - x @ c)[:, None]
        P = (P - K[:, :, None] * Pc[:, None, :]) / lams[:, None, None]
        P = 0.5 * (P + np.swapaxes(P, 1, 2))
        out[:, k] = x
    return out


@app.function
def weighted_batch(C, y, k, lam=1.0):
    """The batch answer at step k: argmin sum_{i <= k} lam^(k - i) (y_i - c_i^T x)^2, by numpy lstsq (an SVD solver)."""
    root_w = np.sqrt(lam ** np.arange(k, -1, -1.0))
    return np.linalg.lstsq(C[:k + 1] * root_w[:, None], y[:k + 1] * root_w, rcond=None)[0]


@app.function
def estimate_std(C, lam, k, sigma):
    """The exact standard deviation of the mass estimate at step k: the root of entry (0, 0) of sigma^2 Q^-1 S Q^-1.

    Q = sum lam^(k-i) c c^T and S = sum lam^(2(k-i)) c c^T: the estimate is a weighted sum of the noises.
    """
    Q, S = np.zeros((2, 2)), np.zeros((2, 2))
    for c in C[:k + 1]:
        cc = np.outer(c, c)
        Q, S = lam * Q + cc, lam * lam * S + cc
    Qi = np.linalg.inv(Q)
    return float(sigma * math.sqrt((Qi @ S @ Qi)[0, 0]))


@app.function
def rule_std(C, lam, sigma):
    """Rule of thumb for a long run: sigma sqrt((1 - lam)/(1 + lam) [R^-1]_00) with R = mean of c c^T."""
    R = C.T @ C / len(C)
    return float(sigma * math.sqrt((1.0 - lam) / (1.0 + lam) * np.linalg.inv(R)[0, 0]))


@app.function
def rule_lag(lam):
    """Steps until the weight of the data before a change falls to 10 %: ln 0.1 / ln lam."""
    return math.log(0.1) / math.log(lam) if lam < 1.0 else math.inf


@app.function
def lag_steps(m_est, m_new, jump, dm, frac=0.1):
    """Steps after the jump until the mass error stays below frac |dm|. None if it never does."""
    err = np.abs(np.asarray(m_est)[jump:] - m_new)
    bad = np.nonzero(err > frac * abs(dm))[0]
    if len(bad) and bad[-1] == len(err) - 1:
        return None
    return int(bad[-1] + 1) if len(bad) else 0


@app.function
def tradeoff_curve(sigma=0.5, amp=0.5, lams=None):
    """For each forgetting factor: the lag after a jump (noise-free run) and the noise std just before the jump."""
    s = setting()
    lams = np.linspace(0.95, 0.999, 50) if lams is None else np.asarray(lams, dtype=float)
    _, C = regressors(amp)
    y = np.sum(C * true_params(1.0), axis=1)
    est = rls_many(C, np.broadcast_to(y, (len(lams), len(y))), lams)
    rows = []
    for lam, run in zip(lams, est):
        lag = lag_steps(run[:, 0], s["m0"] + 1.0, s["jump"], 1.0)
        rows.append({"lam": float(lam), "lag": None if lag is None else lag * s["dt"],
                     "std": estimate_std(C, float(lam), s["jump"] - 1, sigma),
                     "rule_lag": rule_lag(float(lam)) * s["dt"], "rule_std": rule_std(C, float(lam), sigma)})
    return rows


@app.function
def sci(value, digits=2):
    """A number as LaTeX for the live text: 0, plain for 0.001 <= |v| < 1000, else m \\times 10^{k}."""
    v = float(value)
    if not math.isfinite(v):
        return r"\infty"
    if v == 0.0:
        return "0"
    if 1e-3 <= abs(v) < 1e3:
        return f"{v:.{digits + 1}g}"
    mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does recursive least squares compute at each step?",
         "Exactly the batch least-squares answer for all data so far, but with a fixed cost per step: "
         "one gain K, one correction of the estimate, one update of P."),
        ("Write the RLS update for a scalar measurement y = $c^{\\top}$ x + e with forgetting factor lambda.",
         "K = P c / (lambda + $c^{\\top}$ P c); x <- x + K (y - $c^{\\top}$ x); P <- (P - K $c^{\\top}$ P) / lambda."),
        ("What is the innovation in RLS?",
         "$y_{k}$ - $c_{k}^{\\top}$ $x_{k-1}$: the part of the new reading that the old estimate did not predict."),
        ("Which identity turns the information form $Q_{k+1}$ = $Q_{k}$ + c $c^{\\top}$ into the update of P = $Q^{-1}$?",
         "The matrix inversion lemma: (A + B C D)${}^{-1}$ = $A^{-1}$ - $A^{-1}$ B ($C^{-1}$ + D $A^{-1}$ B)${}^{-1}$ D $A^{-1}$."),
        ("What does a forgetting factor lambda < 1 trade?",
         "Speed against noise. The memory is about 1/(1 - lambda) steps. After a change, old data keeps the weight "
         "$\\lambda^{j}$ after j steps. The noise std scales like sqrt((1 - lambda)/(1 + lambda))."),
        ("Why can a constant velocity not separate mass from friction in F = m a + b v?",
         "With a = 0 every regressor c = (0, v) points the same way. The sum of c $c^{\\top}$ has rank 1, so the normal "
         "equations have no unique answer."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Least squares: smallest squared error",
         r"A least-squares estimate is an $x$ that minimizes the sum of squared errors $\sum_i (F_i - c_i^\top x)^2$."),
        ("T2", "Running sums grow by one term",
         r"A sum over all readings so far grows by one term per new reading: $Q_{k+1} = Q_k + c_{k+1} c_{k+1}^\top$."),
        ("T3", "Geometric weights sum to 1/(1-λ)",
         r"For every $\lambda$ with $0 < \lambda < 1$, the weights $1, \lambda, \lambda^2, \dots$ sum to $1/(1 - \lambda)$."),
        ("T4", "Variance of a weighted noise sum",
         r"For independent noises $e_i$ of variance $\sigma^2$: $\operatorname{Var}\big(\sum_i w_i e_i\big) = \sigma^2 \sum_i w_i^2$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("N", "Normal equations, Q x = r", ["T1"]),
        ("R", "Update: gain times innovation", ["N", "T2"]),
        ("L", "Inversion lemma removes the inverse", ["R"]),
        ("F", "Forgetting: memory 1/(1-λ)", ["L", "T3"]),
        ("S", "Short memory follows, long memory averages", ["F", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Three readings of one constant x are 1, 2 and 3, each with $c_{i}$ = 1. What is the least-squares estimate?",
         "2", ["3", "6", "1"],
         r"Here $Q = 3$ and $r = 1 + 2 + 3 = 6$, so $x = 6/3 = 2$: the mean. "
         "The answer 3 keeps only the last reading, and 6 forgets to divide by Q. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "Every regressor $c_{i}$ points along (1, 0). What is the rank of Q, the sum of the $c_{i}$ $c_{i}$ᵀ?",
         "1", ["2", "The number of readings"],
         r"Each $c_i c_i^\top$ maps every vector onto the line of $(1, 0)$, and so does their sum. "
         "More readings along the same line add no new direction. "
         "If this was new, read [Rank and null space](../linear_algebra/03_rank_null_space.py), section 1."),
        ("footing", "You average n independent readings, each with standard deviation σ. "
                    "What is the standard deviation of the average?",
         "σ divided by √n", ["σ divided by n", "σ", "σ times √n"],
         r"The variance of the sum is $n\sigma^2$, so the mean has the variance $\sigma^2/n$. "
         r"The answer $\sigma/n$ divides the standard deviation like a variance. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        (1, "RLS has used 300 readings, and a new one arrives. How does its estimate compare with a batch solve on all 301 readings?",
         "Equal to it up to rounding",
         ["An approximation that drifts over time", "An average of the latest readings only"],
         "RLS rewrites the batch answer exactly (first derivation), so the only gap is rounding. "
         "A drift appears only from an asymmetric P with forgetting, and the code removes it (second derivation)."),
        (1, "You double the sensor noise $\\sigma_{e}$. What happens to the standard deviation of the mass estimate at 6 s?",
         "It doubles", ["It stays the same", "It grows by √2", "It quadruples"],
         r"The estimate is linear in the readings, so its standard deviation is $\sigma_e \sqrt{P_{00}}$ (T4). "
         r"$P$ depends only on the regressors. The answer √2 treats the variance as if it doubled."),
        (2, "You make the box three times heavier at λ = 0.98. What happens to the lag after the jump, in steps?",
         "It stays the same", ["It triples", "It falls to a third"],
         "The noise-free estimate is linear in the data, and the 10 % band scales with the jump. "
         "So the lag is 107 steps for a 1 kg box and for a 3 kg box. "
         "The answer 'It triples' assumes that a larger jump takes longer to close."),
        (2, "You lower λ from 0.99 to 0.96. What happens to the noise std of the mass estimate before the jump?",
         "It grows", ["It shrinks", "It stays the same"],
         r"A shorter memory (T3) averages fewer readings, so less noise cancels (T4). "
         "The std grows from 0.0168 kg to 0.0334 kg. "
         "The answer 'It shrinks' assumes that fresh readings carry less noise than old ones."),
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
def test_rls_equals_the_batch_answer_at_every_step():
    # Seeded noise, so the test is deterministic.
    _, C = regressors(0.5)
    y = forces(C, true_params(1.5), 0.5, seed=3)
    xs, _ = rls(C, y)
    for k in (2, 17, 150, 299, 300, 599):
        assert np.allclose(xs[k], weighted_batch(C, y, k), atol=1e-9)


@app.function
def test_forgetting_equals_the_exponentially_weighted_batch():
    _, C = regressors(0.5)
    y = forces(C, true_params(1.5), 0.5, seed=4)
    for lam in (0.95, 0.98, 0.995):
        xs, _ = rls(C, y, lam)
        for k in (5, 320, 599):
            assert np.allclose(xs[k], weighted_batch(C, y, k, lam), atol=1e-8)


@app.function
def test_an_asymmetric_p_drifts_without_symmetrizing():
    # Seeded: deterministic. Without the fix the gap to the batch answer grows by about 1/lam per step.
    _, C = regressors(0.5)
    y = forces(C, true_params(1.5), 0.5, seed=4)
    raw = rls(C, y, 0.95, symmetrize=False)[0]
    fixed = rls(C, y, 0.95)[0]
    exact = weighted_batch(C, y, 599, 0.95)
    assert np.max(np.abs(raw[599] - exact)) > 1e-5 and np.max(np.abs(fixed[599] - exact)) < 1e-9


@app.function
def test_covariance_form_matches_the_information_form():
    _, C = regressors(0.7)
    y = forces(C, true_params(0.0), 0.5, seed=5)
    for lam in (1.0, 0.97):
        _, Ps = rls(C, y, lam)
        for k in (10, 400):
            Q = (C[:k + 1].T * lam ** np.arange(k, -1, -1.0)) @ C[:k + 1]
            assert np.allclose(Ps[k] @ Q, np.eye(2), atol=1e-8)


@app.function
def test_vector_runs_match_single_runs():
    _, C = regressors(0.5)
    y = forces(C, true_params(1.5), 0.5, seed=6)
    lams = np.array([1.0, 0.99, 0.96])
    many = rls_many(C, np.broadcast_to(y, (3, len(y))), lams)
    for lam, run in zip(lams, many):
        assert np.allclose(run, rls(C, y, lam)[0], atol=1e-9)


@app.function
def test_exact_std_matches_a_monte_carlo_run():
    # 4,000 seeded runs: the sample std has a relative standard error near 1.1 %. The 5 % tolerance is about
    # 4.5 standard errors, so a correct formula fails with a probability below 1e-5.
    s = setting()
    _, C = regressors(0.5)
    X = true_params(0.0)
    Y = np.sum(C * X, axis=1) + np.random.default_rng(7).normal(0.0, 0.5, (4000, s["n"]))
    for lam in (1.0, 0.97):
        est = rls_many(C, Y, np.full(4000, lam))[:, s["jump"] - 1, 0]
        assert abs(np.std(est) / estimate_std(C, lam, s["jump"] - 1, 0.5) - 1.0) < 0.05


@app.function
def test_rules_of_thumb_match_the_exact_numbers():
    _, C = regressors(0.5)
    for row in tradeoff_curve(lams=[0.96, 0.97, 0.98, 0.99]):
        assert abs(row["lag"] / row["rule_lag"] - 1.0) < 0.15
        assert abs(row["std"] / row["rule_std"] - 1.0) < 0.10


@app.function
def test_matrix_inversion_lemma():
    # Seeded random matrices: deterministic.
    rng = np.random.default_rng(8)
    A = np.eye(3) + 0.1 * rng.normal(size=(3, 3))
    A = A @ A.T
    B, Cm, D = rng.normal(size=(3, 2)), np.diag([2.0, 0.5]), rng.normal(size=(2, 3))
    Ai = np.linalg.inv(A)
    lemma = Ai - Ai @ B @ np.linalg.inv(np.linalg.inv(Cm) + D @ Ai @ B) @ D @ Ai
    assert np.allclose(lemma, np.linalg.inv(A + B @ Cm @ D), atol=1e-10)


@app.function
def test_constant_velocity_cannot_separate_mass_and_friction():
    C = np.column_stack([np.zeros(50), np.full(50, 0.4)])          # a = 0, v = 0.4 m/s
    assert np.linalg.matrix_rank(C.T @ C) == 1
    assert np.linalg.matrix_rank(regressors(0.5)[1][:3].T @ regressors(0.5)[1][:3]) == 2


@app.function
def test_quiz_answers():
    # Footing: the least-squares mean, the rank of a sum of parallel outer products, the std of a mean.
    ones = np.ones((3, 1))
    assert abs(float(np.linalg.lstsq(ones, np.array([1.0, 2.0, 3.0]), rcond=None)[0][0]) - 2.0) < 1e-12
    parallel = np.array([[1.0, 0.0], [2.0, 0.0], [-0.5, 0.0]])
    assert np.linalg.matrix_rank(parallel.T @ parallel) == 1
    # Mean of n = 16 readings with sigma = 1, 200,000 seeded runs: the sample std has a relative standard error
    # of sqrt(1 / 400,000) = 0.16 %; a 2 % tolerance fails a correct claim with a probability below 1e-30.
    means = np.random.default_rng(12).normal(0.0, 1.0, (200_000, 16)).mean(axis=1)
    assert abs(float(np.std(means)) / (1.0 / 4.0) - 1.0) < 0.02
    # Section 1: RLS equals the batch answer at step 300; the std of the estimate is linear in sigma_e.
    s = setting()
    _, C = regressors(0.5)
    y = forces(C, true_params(0.0), 0.5, seed=9)
    assert np.allclose(rls(C, y)[0][300], weighted_batch(C, y, 300), atol=1e-9)
    assert abs(estimate_std(C, 1.0, s["n"] - 1, 1.0) / estimate_std(C, 1.0, s["n"] - 1, 0.5) - 2.0) < 1e-12
    # Section 2: the lag (noise-free runs, lambda = 0.98) is 107 steps for 1 kg and for 3 kg; the noise std grows.
    for dm in (1.0, 3.0):
        clean = rls(C, np.sum(C * true_params(dm), axis=1), 0.98)[0]
        assert lag_steps(clean[:, 0], s["m0"] + dm, s["jump"], dm) == 107
    assert abs(estimate_std(C, 0.99, s["jump"] - 1, 0.5) - 0.0168) < 5e-5
    assert abs(estimate_std(C, 0.96, s["jump"] - 1, 0.5) - 0.0334) < 5e-5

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
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Recursive least squares and the forgetting factor

    A mobile arm picks up a box of unknown mass. Its force controller needs the new mass within a second, not after the task.
    Recursive least squares (RLS) updates the least-squares estimate with each new force reading, at a fixed cost per step.
    A forgetting factor lets the estimate follow a change of the mass.

    | Where this idea lives in the repository | File |
    |---|---|
    | Physical parameters of a digital twin from tracked motion | [`integrations/real2worlds2real/calibration.py`](../../integrations/real2worlds2real/calibration.py) |
    | The batch problem: normal equations and their cost | [`foundations/07_least_squares.py`](../foundations/07_least_squares.py) |
    | The Kalman filter: RLS with a moving state | [`robotics/06_kalman_1d.py`](../robotics/06_kalman_1d.py) |
    | Weights from the noise: BLUE | [`03_blue_weighted_least_squares.py`](03_blue_weighted_least_squares.py) |

    Notation: the cart reads its acceleration $a_k$, its velocity $v_k$ and the force $F_k$ every $10$ ms.
    The unknown is $x = (m, b)$: mass and viscous friction. The model is $F_k = c_k^\top x + e_k$ with $c_k = (a_k, v_k)$.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) derives RLS as Proposition 3.92 (pages 64 to 66), after weighted least squares (Proposition 3.91, page 63).
    Lecture 13 of the 2018 notes covers the same derivation. The textbook leaves the forgetting factor to Homework 6 (Remark 3.94, page 66).
    Our source for it is Åström and Wittenmark, Adaptive Control (2nd edition, 1995), chapter 2.
    This notebook copies no text, code or figure of the course. The words, numbers and code are our own.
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
    ## 1. One reading at a time, and still the batch answer

    A new force reading arrives every 10 ms. A batch solve from all readings costs more at every step. Can we reuse the last answer?
    The least-squares answer (T1) at step $k$ solves the normal equations $Q_k\,\hat x_k = \sum_{i \le k} c_i F_i$ with $Q_k = \sum_{i \le k} c_i c_i^\top$.
    Each new reading adds one term to each sum (T2): $Q_{k+1} = Q_k + c_{k+1} c_{k+1}^\top$. So the new answer is the old one plus a correction.
    The correction is a gain times the innovation: $\hat x_{k+1} = \hat x_k + K_{k+1}\,(F_{k+1} - c_{k+1}^\top \hat x_k)$.
    The gain still needs $P_k = Q_k^{-1}$. A fresh inverse at every step would cost a solve again.
    The matrix inversion lemma updates $P_k$ without an inverse: $K = P_k c/(1 + c^\top P_k c)$ and $P_{k+1} = P_k - K c^\top P_k$.
    RLS needs a start: the batch answer of the first two readings, where $Q$ first has full rank.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    batch = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"F_k &= m\,a_k + b\,v_k + e_k,\quad \sigma_e = \note{ss}{\tangle{sigma}}\ \text{N} \\"
                r"v_k &= \note{vv}{\tangle{amp}}\,\sin(2\pi t_k)\ \text{m/s}"
                r"\end{aligned}"
            ),
            parameters={
                "sigma": {"value": 0.5, "min_value": 0.05, "max_value": 3.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "amp": {"value": 0.5, "min_value": 0.1, "max_value": 1.5, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={"ss": "noise of the force sensor", "vv": "speed amplitude of the test motion"},
            theme="light",
        )
    )
    return (batch,)


@app.cell(hide_code=True)
def _(ObservablePlot, batch, mo):
    _v, _v0 = batch.values, batch.committed_values
    _s = setting()
    _t, _C = regressors(_v["amp"])
    _X = true_params(0.0)
    _y = forces(_C, _X, _v["sigma"], seed=1)
    _xs, _Ps = rls(_C, _y)
    _xs0 = rls(regressors(_v0["amp"])[1], forces(regressors(_v0["amp"])[1], _X, _v0["sigma"], seed=1))[0]
    _ks = list(range(4, _s["n"], 25)) + [_s["n"] - 1]
    _batch = {k: weighted_batch(_C, _y, k) for k in _ks}
    gap1 = max(float(np.max(np.abs(_xs[k] - _batch[k]))) for k in _ks)
    _std = _v["sigma"] * np.sqrt(_Ps[:, 0, 0])
    _R = _C.T @ _C / len(_C)
    _guide = _v["sigma"] * np.sqrt(np.linalg.inv(_R)[0, 0] / (np.arange(_s["n"]) + 1.0))
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    est_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 6], label: "time t (s)" },
            y: { domain: [3, 5], grid: true, label: "mass estimate (kg)" },
            color: { legend: true, domain: ["RLS", "batch solve", "true mass"], range: ["#246bce", "#222222", "#888888"] },
            marks: [
                Plot.ruleY([4], { stroke: "#888888", strokeWidth: 1.5 }),
                Plot.line(before, { x: "t", y: "m", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "t", y: "m", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(dots, { x: "t", y: "m", stroke: "#222222", r: 4, clip: true }),
            ],
        })
        """,
        variables={
            "rows": [{"t": float(a), "m": float(b)} for a, b in zip(_t[2:], _xs[2:, 0])],
            "before": [{"t": float(a), "m": float(b)} for a, b in zip(_t[2:], _xs0[2:, 0])],
            "dots": [{"t": float(_t[k]), "m": float(_batch[k][0])} for k in _ks],
        },
        width=400,
        height=280,
    )
    std_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { type: "log", domain: [0.02, 6], ticks: [0.03, 0.1, 0.3, 1, 3], tickFormat: (d) => String(d), label: "time t (s)" },
            y: { type: "log", domain: [1e-3, 1], ticks: [1e-3, 1e-2, 1e-1, 1], tickFormat: power, grid: true, label: "std of the mass estimate (kg)" },
            marks: [
                Plot.line(guide, { x: "t", y: "s", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "t", y: "s", stroke: "#b45b1b", strokeWidth: 2 }),
            ],
        });
        """,
        variables={"rows": [{"t": float(a), "s": float(b)} for a, b in zip(_t[2:], _std[2:])],
                   "guide": [{"t": float(a), "s": float(b)} for a, b in zip(_t[2:], _guide[2:])]},
        width=300,
        height=280,
    )
    final1 = {"m": float(_xs[-1, 0]), "b": float(_xs[-1, 1]), "std": float(_std[-1]), "std_early": float(_std[50])}
    mo.vstack(
        [
            batch,
            mo.hstack([est_plot, std_plot], justify="start", gap=1),
            mo.md(
                rf"""
                After 6 s, RLS gives $\hat m = {final1["m"]:.3f}$ kg and $\hat b = {final1["b"]:.3f}$ N s/m. The truth is 4 kg and 2 N s/m.
                The largest gap between RLS and a fresh batch solve, over the black dots, is ${sci(gap1)}$.
                Left: RLS (blue), batch solves (black circles), the dashed gray estimate before your last drag.
                Right: $\sigma_e \sqrt{{P_{{k,00}}}}$, the standard deviation of $\hat m$ (orange), and a slope $-1/2$ guide (dotted).
                """
            ),
        ],
        gap=0.6,
    )
    return final1, gap1


@app.cell(hide_code=True)
def _(batch, final1, gap1, mo):
    mo.md(rf"""
    **Analogy.** A running average keeps only the sum and the count. Each new number updates both, and the list itself can go.
    RLS keeps $\hat x$ and $P$ in the same way.

    **Do.** Predict first, then drag to check:

    1. Double $\sigma_e$. What happens to the orange curve?
    2. Halve the speed amplitude. Does the estimate become better or worse?
    3. Watch the blue line and the black circles. Can they ever part?

    **Observe.** The gap of ${sci(gap1)}$ is rounding: RLS and the batch solve are the same number.
    The standard deviation of $\hat m$ is ${final1["std_early"]:.3f}$ kg at 0.5 s and ${final1["std"]:.4f}$ kg at 6 s.
    It falls like $1/\sqrt{{k}}$, and it grows with $\sigma_e = {batch.values["sigma"]:.2f}$ N.
    A slower test motion gives smaller regressors $c_k$, so the same noise means more doubt about $m$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_batch = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_batch])
    return (check_batch,)


@app.cell(hide_code=True)
def _(check_batch, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_batch.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Forget the past, follow the change

    At $t = 3$ s the arm picks up a box, and $m$ jumps. Plain RLS weighs the old readings as much as the new ones.
    Its estimate crawls towards the new mass. How can old readings count less than new ones?
    A forgetting factor $\lambda < 1$ discounts a reading of age $j$ by $\lambda^j$.
    Only two lines change: $K = P c/(\lambda + c^\top P c)$ and $P \leftarrow (P - K c^\top P)/\lambda$.
    The weights sum to $1/(1 - \lambda)$ (T3), so the memory is about $1/(1 - \lambda)$ readings.
    A short memory follows fast. But it averages fewer readings, so less noise cancels (T4).
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    forget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"J_k(x) &= \textstyle\sum_{i \le k} \note{ll}{\tangle{lam}}^{\,k-i}\,(F_i - c_i^\top x)^2 \\"
                r"m &: 4 \to 4 + \note{dm}{\tangle{dm}}\ \text{kg at } t = 3\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "lam": {"value": 0.98, "min_value": 0.95, "max_value": 0.999, "step": 0.001, "digits": 3, "color": WEIGHT},
                "dm": {"value": 1.5, "min_value": 0.5, "max_value": 3.0, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={"ll": "forgetting factor: weight per step of age", "dm": "mass of the box"},
            theme="light",
        )
    )
    return (forget,)


@app.cell(hide_code=True)
def _():
    curve = tradeoff_curve()
    return (curve,)


@app.cell(hide_code=True)
def _(ObservablePlot, curve, forget, mo):
    _v, _v0 = forget.values, forget.committed_values
    _s = setting()
    _t, _C = regressors(0.5)
    _X = true_params(_v["dm"])
    _y = forces(_C, _X, 0.5, seed=2)
    _xs = rls(_C, _y, _v["lam"])[0]
    _xs1 = rls(_C, _y, 1.0)[0]
    _xs0 = rls(_C, forces(_C, true_params(_v0["dm"]), 0.5, seed=2), _v0["lam"])[0]
    _clean = rls(_C, np.sum(_C * _X, axis=1), _v["lam"])[0]
    _lag = lag_steps(_clean[:, 0], _s["m0"] + _v["dm"], _s["jump"], _v["dm"])
    track_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 6], label: "time t (s)" },
            y: { domain: [2, 8], grid: true, label: "mass (kg)" },
            color: { legend: true, domain: ["λ as set", "λ = 1", "true mass"], range: ["#246bce", "#b45b1b", "#444444"] },
            marks: [
                Plot.line(truth, { x: "t", y: "m", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(before, { x: "t", y: "m", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(plain, { x: "t", y: "m", stroke: "#b45b1b", strokeWidth: 1.5, clip: true }),
                Plot.line(rows, { x: "t", y: "m", stroke: "#246bce", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={
            "rows": [{"t": float(a), "m": float(b)} for a, b in zip(_t[2:], _xs[2:, 0])],
            "plain": [{"t": float(a), "m": float(b)} for a, b in zip(_t[2:], _xs1[2:, 0])],
            "before": [{"t": float(a), "m": float(b)} for a, b in zip(_t[2:], _xs0[2:, 0])],
            "truth": [{"t": float(a), "m": float(b)} for a, b in zip(_t, _X[:, 0])],
        },
        width=400,
        height=280,
    )
    _now = {"lag": None if _lag is None else _lag * _s["dt"], "std": estimate_std(_C, _v["lam"], _s["jump"] - 1, 0.5)}
    trade_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0, 3.2], label: "lag after the jump (s)" },
            y: { domain: [0, 0.045], grid: true, label: "noise std of m̂ (kg)" },
            marks: [
                Plot.line(curve, { x: "rule_lag", y: "rule_std", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.dot(curve.filter((r) => r.lag !== null), { x: "lag", y: "std", fill: "#a23b78", r: 2.5 }),
                Plot.dot(now.lag === null ? [] : [now], { x: "lag", y: "std", stroke: "#a23b78", r: 7, strokeWidth: 2 }),
            ],
        })
        """,
        variables={"curve": [{k: r[k] for k in ("lag", "std", "rule_lag", "rule_std")} for r in curve if r["rule_lag"] < 3.2],
                   "now": _now},
        width=320,
        height=280,
    )
    track = {"lag": _lag, "std": _now["std"], "rule_lag": rule_lag(_v["lam"]), "rule_std": rule_std(_C, _v["lam"], 0.5),
             "plain_end": float(_xs1[-1, 0]), "end": float(_xs[-1, 0]), "memory": 1.0 / (1.0 - _v["lam"])}
    _lag_text = f"after more than {_s['n'] - _s['jump']} steps" if _lag is None else f"after {_lag} steps ({_lag * _s['dt']:.2f} s)"
    mo.vstack(
        [
            forget,
            mo.hstack([track_plot, trade_plot], justify="start", gap=1),
            mo.md(
                rf"""
                With $\lambda = {_v["lam"]:.3f}$ the memory is $1/(1 - \lambda) = {track["memory"]:.0f}$ readings.
                The error of the noise-free run falls below 10 % of the jump {_lag_text}.
                At $t = 6$ s: $\hat m = {track["end"]:.2f}$ kg with $\lambda$ as set, ${track["plain_end"]:.2f}$ kg with $\lambda = 1$.
                The truth is ${4 + _v["dm"]:.1f}$ kg. Left: the estimates and the truth; dashed gray is the estimate before your last drag.
                Right: each pink dot is one $\lambda$ between 0.95 and 0.992. The ring is your $\lambda$. The dotted line is the rule of thumb.
                """
            ),
        ],
        gap=0.6,
    )
    return (track,)


@app.cell(hide_code=True)
def _(mo, track):
    _lag = f"more than {setting()['n'] - setting()['jump']} steps" if track["lag"] is None else f"{track['lag']} steps"
    mo.md(rf"""
    **Analogy.** A thermostat that averages the last hour ignores a door left open. One that averages the last minute reacts at once.
    It also jumps with every draft.

    **Do.** Predict first, then drag to check:

    1. Move $\lambda$ from 0.992 down to 0.95. Which way does the ring move on the right?
    2. Set the box to 1 kg, then to 3 kg. Does the lag in seconds change?
    3. Find the $\lambda$ that settles within 1 s. What noise std do you pay for it?

    **Observe.** The measured lag is {_lag}; the rule $\ln 0.1 / \ln\lambda$ predicts {track["rule_lag"]:.0f} steps.
    The noise std one step before the jump is ${track["std"]:.4f}$ kg; the rule $\sigma_e\sqrt{{(1-\lambda)/(1+\lambda)\,[R^{{-1}}]_{{00}}}}$ gives ${track["rule_std"]:.4f}$ kg.
    The lag does not depend on the box: the noise-free estimate is linear in the data.
    No $\lambda$ gives both a short lag and a low noise. The pink dots trace that trade.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_forget = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_forget])
    return (check_forget,)


@app.cell(hide_code=True)
def _(check_forget, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_forget.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: from the batch answer to the recursion": mo.md(r"""
            Why look for a recursion? Each new reading adds one term to each sum (T2), so the answer should change by one step.
            The batch answer solves $Q_k \hat x_k = r_k$ with $Q_k = \sum_{i \le k} c_i c_i^\top$ and $r_k = \sum_{i \le k} c_i F_i$.
            Both sums grow by one term: $Q_{k+1} = Q_k + c\,c^\top$ and $r_{k+1} = r_k + c\,F$, with $c = c_{k+1}$ and $F = F_{k+1}$.
            Write $r_k = Q_k \hat x_k = (Q_{k+1} - c\,c^\top)\hat x_k$. Then $Q_{k+1}\hat x_{k+1} = Q_{k+1}\hat x_k + c\,(F - c^\top \hat x_k)$.
            Multiply by $Q_{k+1}^{-1}$: $\hat x_{k+1} = \hat x_k + Q_{k+1}^{-1} c\,(F - c^\top \hat x_k)$.
            The test `test_rls_equals_the_batch_answer_at_every_step` compares with numpy's SVD solver at six steps.
            Source: textbook Proposition 3.92, step 2 (page 65).
            """),
            "Derivation: the update of P with the matrix inversion lemma": mo.md(r"""
            Why the lemma? The recursion needs $Q_{k+1}^{-1}$, and a fresh inverse at every step costs a solve.
            The lemma turns the inverse of a rank-one update into one scalar division.
            The lemma: $(A + BCD)^{-1} = A^{-1} - A^{-1}B\,(C^{-1} + DA^{-1}B)^{-1} DA^{-1}$.
            Put $A = Q_k$, $B = c$, $C = 1$, $D = c^\top$. The inner inverse is the scalar $1/(1 + c^\top P_k c)$.
            So $P_{k+1} = P_k - P_k c\,c^\top P_k/(1 + c^\top P_k c)$, and $P_{k+1}c = P_k c/(1 + c^\top P_k c) = K$.
            With forgetting, $Q_{k+1} = \lambda Q_k + c\,c^\top$. Put $A = \lambda Q_k$, and $\lambda$ enters the two places above.
            Tests: `test_matrix_inversion_lemma` and `test_covariance_form_matches_the_information_form`.
            Source: textbook page 66.

            One numerical detail: rounding makes $P$ slightly asymmetric, and the division by $\lambda$ grows that part.
            Our code keeps $P = (P + P^\top)/2$ after each step.
            The test `test_an_asymmetric_p_drifts_without_symmetrizing` shows the drift without this line.
            """),
            "Derivation: the noise std and the lag with forgetting": mo.md(r"""
            Why compute the noise? A short memory follows a jump fast, and we want to know its price.
            The estimate is $\hat x_k = Q_k^{-1}\sum_i \lambda^{k-i} c_i F_i$, a weighted sum of the readings.
            By T4, its noise part is $Q_k^{-1}\sum_i \lambda^{k-i} c_i e_i$, with covariance $\sigma_e^2\,Q_k^{-1} S_k Q_k^{-1}$ and $S_k = \sum_i \lambda^{2(k-i)} c_i c_i^\top$.
            For a long run, $Q_k \approx R/(1-\lambda)$ and $S_k \approx R/(1-\lambda^2)$ with $R$ the mean of $c\,c^\top$.
            This gives the covariance $\sigma_e^2\,R^{-1}(1-\lambda)/(1+\lambda)$.
            After a jump, the readings before it keep the share $\lambda^j$ of the weight after $j$ steps.
            So the error falls to 10 % after about $\ln 0.1/\ln\lambda$ steps.
            Tests: `test_exact_std_matches_a_monte_carlo_run` and `test_rules_of_thumb_match_the_exact_numbers`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** A colleague runs RLS on a robot that drives at a constant speed for an hour.
            The mass estimate stops making sense, and $P$ grows without bound with $\lambda = 0.99$. Explain why.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            At constant speed $a = 0$, so each regressor $c = (0, v)$ points the same way.
            The data hold no information about $m$. With $\lambda = 1$, $P$ would only stop shrinking in that direction.
            With $\lambda < 1$, each step divides $P$ by $\lambda$ in that direction, so it grows like $\lambda^{-k}$: estimator windup.
            The fix: excite the system, or stop forgetting when the data are poor.
            The test `test_constant_velocity_cannot_separate_mass_and_friction` shows the rank loss.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the second derivation.
            Then read Proposition 3.92 of the ROB 501 textbook (pages 64 to 66).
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
