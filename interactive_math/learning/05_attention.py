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
def softmax(scores, visible=None):
    """Softmax over the last axis. visible[i] = False hides key i: its score becomes -inf and its weight 0.

    The row maximum is subtracted first. This changes no weight (shift invariance) and avoids overflow.
    """
    s = np.asarray(scores, dtype=float)
    if visible is not None:
        s = np.where(visible, s, -np.inf)
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


@app.function
def attention(Q, K, V, visible=None):
    """Scaled dot-product attention softmax(Q K^T / sqrt(d)) V, eq. (1) of Vaswani et al. (2017).

    Q holds one query per row, K one key per row, V one value per row (or one number per key).
    visible[i, j] = True lets query i read key j. Returns (outputs, weights).
    """
    Q = np.atleast_2d(np.asarray(Q, dtype=float))
    K = np.atleast_2d(np.asarray(K, dtype=float))
    weights = softmax(Q @ K.T / math.sqrt(Q.shape[1]), visible)
    return weights @ np.asarray(V, dtype=float), weights


@app.function
def softmax_ratio(s_i, s_j):
    """a_i / a_j = e^(s_i - s_j): the ratio of two softmax weights needs only their two scores."""
    return math.exp(s_i - s_j)


@app.function
def query_vector(r, theta_deg):
    """The query of section 1: length r, direction theta in degrees."""
    t = math.radians(theta_deg)
    return np.array([r * math.cos(t), r * math.sin(t)])


@app.function
def demo_tokens():
    """The four image tokens of section 1.

    Keys: arrows of length 2.5 in a plane (d = 2). Values: the position of each object on the table, in cm.
    """
    angles = np.radians([20.0, 75.0, 160.0, 250.0])
    keys = 2.5 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    values = np.array([15.0, 40.0, 70.0, 90.0])
    return keys, values


@app.function
def read_tokens(r, theta_deg, t):
    """Section 1: the query with length r and angle theta reads the first t demo tokens.

    Returns the query, the scores q . k_i / sqrt(d) (also of the hidden keys), the weights, the output o,
    the visible keys and the softmax denominator "norm": the sum of e^(s_j) over the visible keys.
    """
    keys, values = demo_tokens()
    q = query_vector(r, theta_deg)
    visible = np.arange(len(values)) < t
    out, weights = attention(q, keys, values, visible[None, :])
    scores = keys @ q / math.sqrt(keys.shape[1])
    return {"q": q, "scores": scores, "a": weights[0], "o": float(out[0]), "visible": visible,
            "norm": float(np.sum(np.exp(scores[visible])))}


@app.function
def dot_variance(d):
    """Var(q . k) for q, k in R^d with independent entries of mean 0 and variance 1: d terms of variance 1."""
    return float(d)


@app.function
def scaled_variance(d, p):
    """Var(q . k / d^p) = d / d^(2p) = d^(1 - 2p). The transformer takes p = 1/2: variance 1 for every d."""
    return dot_variance(d) / d ** (2.0 * p)


@app.function
def score_spread(d, p):
    """Standard deviation of q . k / d^p: the square root of d^(1 - 2p)."""
    return math.sqrt(scaled_variance(d, p))


@app.function
def raw_scores(d, n_queries, n_keys, seed):
    """Dot products q . k_i of random q, k_i with independent N(0, 1) entries. Shape (n_queries, n_keys). Seeded."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((n_queries, 1, d))
    k = rng.standard_normal((n_queries, n_keys, d))
    return np.sum(q * k, axis=-1)


@app.function
def query_key_scores(d, n_queries, n_keys, seed):
    """Scores q . k_i of n_keys random keys for each of n_queries random queries, N(0, 1) entries in R^d. Seeded.

    Exact shortcut: for a fixed q, each q . k_i is N(0, |q|^2), independent across the keys,
    and |q|^2 is chi-square with d degrees of freedom. So no d-dimensional vector is needed.
    Returns the scores, shape (n_queries, n_keys), and the query lengths |q|, shape (n_queries,).
    """
    rng = np.random.default_rng(seed)
    length = np.sqrt(rng.chisquare(d, size=n_queries))
    return length[:, None] * rng.standard_normal((n_queries, n_keys)), length


@app.function
def monte_carlo_variance(pairs, d, p):
    """Monte Carlo estimate of Var(q . k / d^p) from the raw scores q . k of independent pairs.

    The mean of q . k is 0, so the estimate is the mean square of the scaled scores.
    """
    s = np.asarray(pairs, dtype=float) / d ** p
    return float(np.mean(s * s))


@app.function
def variance_standard_error(d, p, n_pairs):
    """Standard error of monte_carlo_variance for Gaussian entries and n_pairs independent pairs.

    E[(q . k)^4] = 3 d^2 + 6 d, so one squared score has the variance 2 d^2 + 6 d before the scale.
    The scale 1 / d^p multiplies each squared score, and so the standard error, by 1 / d^(2p).
    """
    return math.sqrt((2.0 * d * d + 6.0 * d) / n_pairs) / d ** (2.0 * p)


@app.function
def gradient_factor(weights):
    """Trace of the softmax Jacobian: sum_i da_i/ds_i = 1 - sum_i a_i^2. It is 0 for a one-hot softmax.

    It is an upper bound on the gain, the largest eigenvalue of J. For n equal weights the gain is only 1/n.
    """
    a = np.asarray(weights, dtype=float)
    return 1.0 - np.sum(a * a, axis=-1)


@app.function
def softmax_jacobian(scores):
    """Jacobian of the softmax: da_i/ds_j = a_i (delta_ij - a_j), so J = diag(a) - a a^T."""
    a = softmax(scores)
    return np.diag(a) - np.outer(a, a)


@app.function
def score_gradient(weights, upstream):
    """dL/ds = J dL/da for each row, without the matrix J: (dL/ds)_i = a_i ((dL/da)_i - sum_j a_j (dL/da)_j)."""
    a = np.asarray(weights, dtype=float)
    g = np.asarray(upstream, dtype=float)
    return a * (g - np.sum(a * g, axis=-1, keepdims=True))


@app.function
def gradient_stats(raw, length, upstream, d, p):
    """Gradient sizes of the teach back for softmax(raw / d^p), one query per row of raw.

    raw holds the scores q . k_i, length holds |q| and upstream holds dL/da of each query.
    The chain rule gives dL/dk_i = (dL/ds_i) q / d^p, so all keys of one query get the length |dL/ds| |q| / d^p.
    Returns the median of |dL/ds|, and the median and the root mean square of this key gradient.
    """
    a = softmax(np.asarray(raw, dtype=float) / d ** p)
    ds = np.linalg.norm(score_gradient(a, upstream), axis=-1)
    dk = ds * np.asarray(length, dtype=float) / d ** p
    return {"score": float(np.median(ds)), "key": float(np.median(dk)), "key_rms": float(np.sqrt(np.mean(dk * dk)))}


@app.function
def weight_stats(raw, d, p):
    """Mean top weight and mean gradient factor of softmax(raw / d^p), one softmax for each row of raw."""
    a = softmax(np.asarray(raw, dtype=float) / d ** p)
    return {"top": float(np.mean(a.max(axis=1))), "grad": float(np.mean(gradient_factor(a)))}


@app.function
def sizes():
    """Sample sizes of section 2: keys for each query, queries for each width, pairs for the variance, dots per row."""
    return {"keys": 16, "queries": 2000, "pairs": 2000, "dots": 48}


@app.function
def section2_samples():
    """Raw scores of section 2 for each d = 2^m, m = 0 ... 10, drawn once with fixed seeds.

    "softmax": q . k_i of random queries (rows) and keys (columns). "length": |q| of each query.
    "upstream": a gradient dL/da with N(0, 1) entries for each query. "pairs": q . k of independent pairs,
    from real d-dimensional vectors. A drag of p only rescales these numbers, so the plots do not flicker.
    """
    n = sizes()
    samples = {}
    for m in range(11):
        scores, length = query_key_scores(2 ** m, n["queries"], n["keys"], seed=2 ** m)
        samples[m] = {"d": 2 ** m, "softmax": scores, "length": length,
                      "upstream": np.random.default_rng(200 + m).standard_normal((n["queries"], n["keys"])),
                      "pairs": raw_scores(2 ** m, n["pairs"], 1, seed=100 + m)[:, 0]}
    return samples


@app.function
def fan(samples, p):
    """Section 2, left plot: q . k / d^p of the first independent pairs, one row for each d, with a fixed jitter."""
    n = sizes()["dots"]
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, n)
    rows = []
    for m, sample in samples.items():
        s = sample["pairs"][:n] / sample["d"] ** p
        rows += [{"y": m + float(j), "s": float(x), "row": m} for x, j in zip(s, jitter)]
    return rows


@app.function
def num(x):
    """A number for the text: three significant digits, no exponent."""
    x = float(x)
    if x == 0.0 or not math.isfinite(x):
        return f"{x:g}"
    if abs(x) >= 1.0 and abs(x - round(x)) < 1e-9:
        return f"{round(x)}"
    return f"{x:.{max(0, 2 - math.floor(math.log10(abs(x))))}f}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does one attention output compute?",
         "A weighted average of the values: o = sum_i a_i v_i, with the weights a = softmax(q . k_i / sqrt(d))."),
        ("Why does attention divide the scores by sqrt(d)?",
         "Entries of mean 0 and variance 1 give Var(q . k) = d. The scale brings the variance back to 1, "
         "so the softmax does not saturate."),
        ("What does a mask do to the attention weights?",
         "A hidden key gets the score -infinity and the weight 0. The visible weights grow but keep their ratios "
         "e^(s_i - s_j), and they still sum to 1."),
        ("What happens when a query gets longer?",
         "Each score is proportional to |q|, so the gaps between the scores grow and the softmax sharpens. "
         "The weights move to the key with the largest q . k_i. Tied keys share them equally. "
         "A zero query gives equal weights."),
        ("What is the Jacobian of the softmax, and when does it vanish?",
         "da_i/ds_j = a_i (delta_ij - a_j). It vanishes when one weight is 1: no gradient reaches the scores."),
        ("In softmax(Q K^T / sqrt(d)) V, what does row i of the softmax hold?",
         "The weights of query i over all keys. They sum to 1. Each weight is positive, or 0 for a key that a mask hides."),
    ]


@app.function
def test_matrix_form_equals_a_loop_over_queries():
    # Brute force: one query at a time, with math.exp and plain Python sums.
    rng = np.random.default_rng(0)
    Q, K, V = rng.normal(size=(3, 5)), rng.normal(size=(4, 5)), rng.normal(size=(4, 2))
    out, A = attention(Q, K, V)
    for i in range(3):
        scores = [sum(Q[i, j] * K[n, j] for j in range(5)) / math.sqrt(5) for n in range(4)]
        e = [math.exp(s) for s in scores]
        w = [x / sum(e) for x in e]
        assert abs(sum(w) - 1.0) < 1e-12
        for n in range(4):
            assert abs(A[i, n] - w[n]) < 1e-12
        for c in range(2):
            assert abs(out[i, c] - sum(w[n] * V[n, c] for n in range(4))) < 1e-12


@app.function
def test_mask_hides_keys_and_keeps_ratios():
    s = np.array([0.3, -1.2, 2.0, 0.7])
    masked = softmax(s, visible=np.array([True, True, False, True]))
    assert masked[2] == 0.0
    # The visible weights equal a softmax over the visible scores alone.
    e = [math.exp(s[i]) for i in (0, 1, 3)]
    assert np.allclose(masked[[0, 1, 3]], [x / sum(e) for x in e], rtol=0.0, atol=1e-15)
    # The ratio of two weights is e^(s_i - s_j), with and without the mask.
    for a in (softmax(s), masked):
        assert abs(a[0] / a[1] - softmax_ratio(s[0], s[1])) < 1e-12
    # A causal mask: query i reads keys 0 ... i only. Each row still sums to 1.
    rng = np.random.default_rng(1)
    _, A = attention(rng.normal(size=(4, 3)), rng.normal(size=(4, 3)), rng.normal(size=4),
                     visible=np.tril(np.ones((4, 4), dtype=bool)))
    assert np.all(A[np.triu_indices(4, 1)] == 0.0)
    assert np.allclose(A.sum(axis=1), 1.0, rtol=0.0, atol=1e-15)


@app.function
def test_softmax_is_shift_invariant_and_does_not_overflow():
    # Exact: a number c added to all scores multiplies the numerator and the denominator by e^c.
    # So no weight changes. math.exp(1000) overflows, so the code must subtract the largest score first.
    s = [0.3, -1.2, 2.0]
    e = [math.exp(x) for x in s]
    for c in (0.0, 700.0, -700.0, 1000.0):
        a = softmax(np.array(s) + c)
        assert np.all(np.isfinite(a))
        assert np.allclose(a, [x / sum(e) for x in e], rtol=0.0, atol=1e-12)
    assert softmax(np.array([1000.0, 0.0])).tolist() == [1.0, 0.0]


@app.function
def test_section1_matches_the_closed_form():
    # Closed form of section 1: s_i = r |k_i| cos(theta - phi_i) / sqrt(d), with the key angles phi_i from atan2.
    # Degrees become radians with pi / 180, not with math.radians. The softmax uses math.exp and plain sums.
    keys, values = demo_tokens()
    d = len(keys[0])
    phi = [math.atan2(k[1], k[0]) for k in keys]
    length = [math.hypot(k[0], k[1]) for k in keys]
    for r, theta in [(1.5, 60.0), (4.0, 205.0), (0.7, 333.0), (2.5, 90.0)]:
        for t in (1, 2, 3, 4):
            read = read_tokens(r, theta, t)
            s = [r * length[i] * math.cos(theta * math.pi / 180.0 - phi[i]) / math.sqrt(d) for i in range(4)]
            e = [math.exp(x) for x in s[:t]]
            a = [x / sum(e) for x in e] + [0.0] * (4 - t)
            assert np.allclose(read["scores"], s, rtol=0.0, atol=1e-12)
            assert np.allclose(read["a"], a, rtol=0.0, atol=1e-12)
            assert abs(read["norm"] - sum(e)) < 1e-9
            assert abs(read["o"] - sum(a[i] * values[i] for i in range(4))) < 1e-9


@app.function
def test_zero_query_reads_the_mean_of_the_visible_values():
    # A zero query gives equal scores, so equal weights: o is the plain mean of the visible values.
    _, values = demo_tokens()
    for t in (1, 2, 3, 4):
        assert abs(read_tokens(0.0, 0.0, t)["o"] - sum(values[:t]) / t) < 1e-12
    # Any query: o is a weighted average, so it lies between the smallest and the largest visible value.
    for r, theta, t in [(4.0, 75.0, 4), (2.5, 200.0, 3), (1.0, 300.0, 2)]:
        o = read_tokens(r, theta, t)["o"]
        assert min(values[:t]) <= o <= max(values[:t])


@app.function
def test_dot_variance_exact_for_random_signs():
    # Exact, no sampling: entries +1 or -1 with probability 1/2 have mean 0 and variance 1.
    # Enumerate all 2^(2d) sign patterns of q and k.
    for d in (1, 2, 3, 4):
        values = []
        for bits in range(2 ** (2 * d)):
            signs = [1.0 if (bits >> j) & 1 else -1.0 for j in range(2 * d)]
            values.append(sum(signs[j] * signs[d + j] for j in range(d)))
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        assert abs(mean) < 1e-12
        assert abs(variance - dot_variance(d)) < 1e-12


@app.function
def test_dot_variance_monte_carlo():
    # Gaussian entries. The kurtosis of q . k is 3 + 6/d <= 9, so the relative standard error of a variance estimate
    # from 40,000 pairs is at most sqrt(8 / 40,000) = 1.4 %. The 8 % tolerance is 5.7 standard errors at d = 1 and
    # more than 10 at the larger d. The spread is a square root, so it gets half the tolerance: 4 %.
    # At d = 1 the squared score has the skewness 8.8. The Edgeworth and the Cramer corrections of the normal tail
    # give about 3e-8. So the two checks fail a correct formula with a probability below 1e-7.
    for d, p in [(1, 0.0), (16, 0.0), (64, 0.0), (64, 0.5), (64, 1.0), (32, 0.25)]:
        pairs = raw_scores(d, 40_000, 1, seed=d)[:, 0]
        estimate = monte_carlo_variance(pairs, d, p)
        assert abs(estimate / scaled_variance(d, p) - 1.0) < 0.08
        assert abs(float(np.std(pairs / d ** p)) / score_spread(d, p) - 1.0) < 0.04


@app.function
def test_standard_error_from_the_exact_fourth_moment():
    # Exact, no sampling: Gauss-Hermite quadrature with 5 nodes integrates polynomials of degree 9 or less
    # in each variable exactly. (q . k)^4 has degree 4 in each entry, so the quadrature gives E[(q . k)^4] exactly.
    nodes, weights = np.polynomial.hermite_e.hermegauss(5)
    weights = weights / weights.sum()
    for d in (1, 2, 3):
        x = np.meshgrid(*([nodes] * (2 * d)), indexing="ij")
        w = np.prod(np.meshgrid(*([weights] * (2 * d)), indexing="ij"), axis=0)
        s = sum(x[j] * x[d + j] for j in range(d))
        for p in (0.0, 0.5, 1.0):
            scaled = s / d ** p
            second, fourth = float(np.sum(w * scaled ** 2)), float(np.sum(w * scaled ** 4))
            assert abs(second - scaled_variance(d, p)) < 1e-9
            # One squared score has the variance E[s^4] - E[s^2]^2 = n_pairs * (standard error)^2.
            assert abs(fourth - second ** 2 - variance_standard_error(d, p, 1) ** 2) < 1e-9


@app.function
def test_softmax_jacobian_matches_finite_differences():
    s = np.array([0.4, -0.9, 1.7, 0.1])
    J = softmax_jacobian(s)
    h = 1e-6
    for j in range(4):
        step = np.zeros(4)
        step[j] = h
        column = (softmax(s + step) - softmax(s - step)) / (2.0 * h)
        assert np.allclose(J[:, j], column, rtol=0.0, atol=1e-9)
    assert abs(np.trace(J) - gradient_factor(softmax(s))) < 1e-12
    # A one-hot softmax has a zero Jacobian: no gradient reaches the scores.
    assert np.abs(softmax_jacobian(np.array([60.0, 0.0, 0.0]))).max() < 1e-20
    # x^T J x is the variance of x under the weights, so no eigenvalue of J is negative.
    # So the largest eigenvalue, the most that J can stretch a gradient, is at most the trace.
    rng = np.random.default_rng(2)
    for _ in range(200):
        s = rng.normal(scale=rng.uniform(0.1, 5.0), size=6)
        eigenvalues = np.linalg.eigvalsh(softmax_jacobian(s))
        assert eigenvalues.min() > -1e-12
        assert eigenvalues.max() <= gradient_factor(softmax(s)) + 1e-12
    # The trace is only an upper bound. n equal weights: J = (I - 1 1^T / n) / n, so the gain is 1/n, the trace 1 - 1/n.
    for n in (2, 5, 16):
        assert abs(np.linalg.eigvalsh(softmax_jacobian(np.zeros(n))).max() - 1.0 / n) < 1e-12
        assert abs(gradient_factor(softmax(np.zeros(n))) - (1.0 - 1.0 / n)) < 1e-12
    # Two tied keys and no other weight (a score of -infinity hides the rest): the gain and the trace are both 1/2.
    tied = np.array([0.3, 0.3, -np.inf, -np.inf, -np.inf])
    assert abs(np.linalg.eigvalsh(softmax_jacobian(tied)).max() - 0.5) < 1e-12
    assert abs(gradient_factor(softmax(tied)) - 0.5) < 1e-12
    # score_gradient gives J times the upstream gradient, row by row.
    rows, upstream = rng.normal(size=(3, 6)), rng.normal(size=(3, 6))
    for row, g, ds in zip(rows, upstream, score_gradient(softmax(rows), upstream)):
        assert np.allclose(ds, softmax_jacobian(row) @ g, rtol=0.0, atol=1e-15)


@app.function
def test_chain_rule_matches_finite_differences():
    # L = g . softmax(K q / d^p) has dL/da = g. Central differences in each entry of q and of K must give
    # dL/dq = sum_i (dL/ds_i) k_i / d^p and dL/dk_i = (dL/ds_i) q / d^p. A difference in the scores gives dL/ds.
    rng = np.random.default_rng(6)
    d, h = 5, 1e-6

    def loss(g, qq, KK, p):
        return float(g @ softmax(KK @ qq / d ** p))

    for p in (0.0, 0.5, 1.0):
        raw, length, upstream, score_norms, key_norms = [], [], [], [], []
        for _ in range(3):
            q, K, g = rng.normal(size=d), rng.normal(size=(4, d)), rng.normal(size=4)
            s = K @ q / d ** p
            ds = np.array([(g @ softmax(s + e) - g @ softmax(s - e)) / (2.0 * h) for e in h * np.eye(4)])
            dq = np.array([(loss(g, q + e, K, p) - loss(g, q - e, K, p)) / (2.0 * h) for e in h * np.eye(d)])
            dK = np.zeros_like(K)
            for i in range(4):
                for j in range(d):
                    step = np.zeros_like(K)
                    step[i, j] = h
                    dK[i, j] = (loss(g, q, K + step, p) - loss(g, q, K - step, p)) / (2.0 * h)
            assert np.allclose(ds, score_gradient(softmax(s), g), rtol=0.0, atol=1e-8)
            assert np.allclose(dq, K.T @ ds / d ** p, rtol=0.0, atol=1e-8)
            assert np.allclose(dK, np.outer(ds, q) / d ** p, rtol=0.0, atol=1e-8)
            raw.append(K @ q)
            length.append(math.sqrt(float(q @ q)))
            upstream.append(g)
            score_norms.append(math.sqrt(float(ds @ ds)))
            key_norms.append(math.sqrt(float(np.sum(dK * dK))))
        # gradient_stats takes the length of the whole key gradient of one query as |dL/ds| |q| / d^p.
        stats = gradient_stats(np.array(raw), length, np.array(upstream), d, p)
        assert abs(stats["score"] - sorted(score_norms)[1]) < 1e-8
        assert abs(stats["key"] - sorted(key_norms)[1]) < 1e-8
        assert abs(stats["key_rms"] - math.sqrt(sum(x * x for x in key_norms) / 3.0)) < 1e-8


@app.function
def test_key_gradient_matches_real_vectors():
    # The teach back takes |q| and the scores from the shortcut of query_key_scores. The independent method
    # draws real d-dimensional vectors and builds each key gradient (dL/ds_i) q / d^p as a full matrix.
    # A median of n samples lies above x when at most n/2 samples lie below x: a binomial tail.
    # These tails, with the distribution of 4 million shortcut queries, give the false-failure probability:
    # the ratio of a 2,000-query median to a 40,000-query median leaves 1 +- 0.13 with a probability of
    # about 2e-10, nearly all of it at d = 4.
    for d, p in ((4, 0.0), (64, 0.5), (256, 0.5)):
        rng = np.random.default_rng(500 + d)
        brute = []
        for _ in range(4):
            q = rng.standard_normal((500, d))
            K = rng.standard_normal((500, 16, d))
            ds = score_gradient(softmax(np.einsum("nd,nkd->nk", q, K) / d ** p), rng.standard_normal((500, 16)))
            dK = ds[:, :, None] * q[:, None, :] / d ** p
            brute.append(np.sqrt(np.sum(dK * dK, axis=(1, 2))))
        scores, length = query_key_scores(d, 40_000, 16, seed=600 + d)
        upstream = np.random.default_rng(700 + d).standard_normal((40_000, 16))
        shortcut = gradient_stats(scores, length, upstream, d, p)["key"]
        assert abs(float(np.median(np.concatenate(brute))) / shortcut - 1.0) < 0.13


@app.function
def test_weight_stats_matches_an_explicit_softmax():
    # Exact, no sampling: a fixed matrix of raw scores q . k_i, the softmax of raw / d^p with math.exp,
    # and plain Python sums for the top weight and the gradient factor 1 - sum_i a_i^2.
    raw = [[2.0, -1.0, 0.5, 3.0], [4.0, 4.0, -3.0, 0.0], [0.0, 1.5, 3.0, -2.5]]
    for d in (4, 64):
        for p in (0.0, 0.25, 0.5, 1.0):
            tops, grads = [], []
            for row in raw:
                e = [math.exp(x / d ** p) for x in row]
                a = [x / sum(e) for x in e]
                tops.append(max(a))
                grads.append(1.0 - sum(x * x for x in a))
            stats = weight_stats(raw, d, p)
            assert abs(stats["top"] - sum(tops) / len(raw)) < 1e-12
            assert abs(stats["grad"] - sum(grads) / len(raw)) < 1e-12


@app.function
def test_fan_rows_are_the_scaled_pairs():
    # The fan shows q . k / d^p, so a drag of p only rescales each dot: dot times d^p gives back the raw pair.
    # The jitter keeps each dot within 0.3 of its row.
    rng = np.random.default_rng(3)
    toy = {m: {"d": 2 ** m, "pairs": rng.normal(size=60) * 2 ** (m / 2)} for m in range(4)}
    n = sizes()["dots"]
    for p in (0.0, 0.25, 0.5, 1.0):
        rows = fan(toy, p)
        assert len(rows) == n * len(toy)
        for m, sample in toy.items():
            dots = [row for row in rows if row["row"] == m]
            assert len(dots) == n
            for dot, raw in zip(dots, sample["pairs"][:n]):
                assert abs(dot["s"] * sample["d"] ** p - raw) < 1e-12 * max(1.0, abs(raw))
                assert abs(dot["y"] - m) <= 0.3


@app.function
def test_top_weight_matches_an_independent_sampler():
    # Section 2 draws the scores with the chi-square shortcut of query_key_scores. The independent method
    # is brute force: real d-dimensional queries and keys, then dot products.
    # Per query, the top weight has a standard deviation of at most 0.21 (largest at d = 4, p = 0). So the
    # standard error is at most 0.0067 for 1,000 brute-force queries and 0.0011 for 40,000 shortcut queries.
    # The tolerance 0.035 is more than 5 standard errors: a correct sampler fails with a probability below 3e-7.
    for d in (4, 64, 256):
        reference, _ = query_key_scores(d, 40_000, 16, seed=1000 + d)
        brute = raw_scores(d, 1000, 16, seed=d)
        for p in (0.0, 0.5):
            assert abs(weight_stats(brute, d, p)["top"] - weight_stats(reference, d, p)["top"]) < 0.035
    # Without the scale, one key takes nearly all the weight at a large d (mean near 0.96, standard error 0.0005).
    assert weight_stats(query_key_scores(1024, 40_000, 16, seed=7)[0], 1024, 0.0)["top"] > 0.95


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    NEUTRAL = {"light": "#444444", "dark": "#cccccc"}
    return MODEL, NEUTRAL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Scaled dot-product attention

    A vision-language-action (VLA) policy reads many tokens at once: camera patches, words of the instruction, its own past actions.
    Each action token must find the few tokens that matter for its next move.
    Attention makes this choice with a dot product, a softmax and a weighted average.

    | Where this idea lives in the repository | File |
    |---|---|
    | VLA lab: models, tutorials and the ICLR 2026 lessons | [`vla/README.md`](../../vla/README.md) |
    | `DiTActionBlock`: self-attention among the action-chunk tokens. The camera, state and instruction features enter through AdaLN, not through attention. | [`vla/vla_lab/models.py`](../../vla/vla_lab/models.py) |
    | Tutorial that trains `FlowMatchingVLA`, a stack of `DiTActionBlock` layers | [`vla/tutorials/05_train_vla_flow_matching_vs_act.py`](../../vla/tutorials/05_train_vla_flow_matching_vs_act.py) |
    | `ChunkTransformer`: one transformer with a causal or a full attention mask. Its mask marks a hidden key with `True`, the opposite of `visible` here. | [`vla/vla_lab/discrete_diffusion.py`](../../vla/vla_lab/discrete_diffusion.py) |
    | Lesson C trains one model with each mask. A test checks that the causal model cannot see later tokens. | [`vla/tools/iclr26_discrete_diffusion.py`](../../vla/tools/iclr26_discrete_diffusion.py), [`vla/tests/test_discrete_diffusion.py`](../../vla/tests/test_discrete_diffusion.py) |
    | `TinyConvEncoder`: softmax-weighted keypoints. Its sharpness `beta` does the job of the query length $r$ of section 1. | [`vla/vla_lab/models.py`](../../vla/vla_lab/models.py) |

    Notation: $q$ is a query, $k_i$ is a key, and $v_i$ is a value. The width of one attention head is $d$.
    In a transformer, learned linear maps make $q$, $k$ and $v$ from each token.
    Source: Vaswani et al. (2017), "Attention Is All You Need", arXiv:1706.03762, section 3.2.1, equation (1).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _keys, _values = demo_tokens()
    mo.md(rf"""
    ## 1. One query reads the keys

    Each token offers a key $k_i$, what it shows, and a value $v_i$, what it gives.
    The query $q$ says what the reader looks for.
    The score $s_i = q \cdot k_i / \sqrt{{d}}$ is large when $q$ and $k_i$ point the same way.
    The softmax turns the scores into weights $a_i = e^{{s_i}} / \sum_j e^{{s_j}}$, positive and with the sum 1.
    The output is the weighted average $o = \sum_i a_i v_i$.
    A mask hides a key: its score becomes $-\infty$ and its weight 0. The visible weights still sum to 1.
    With all queries as the rows of $Q$, one product gives every output: $\operatorname{{softmax}}(Q K^\top / \sqrt{{d}})\, V$.

    In the example, each of the {len(_values)} image tokens shows one object. The keys are arrows in a plane, so $d = {_keys.shape[1]}$.
    The query has the length $r$ and the direction $\theta$.
    Each value is the position of an object on the table, in cm. So $o$ is the place that the policy reaches for.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    reader = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q &= r\,(\cos\theta,\ \sin\theta), \qquad r = \note{len}{\tangle{r}},\ \ "
                r"\theta = \note{ang}{\tangle{th}}^\circ \\"
                r"o &= \sum_{i=1}^{t} \operatorname{softmax}_i\!\Big(\frac{q \cdot k_i}{\sqrt{d}}\Big)\, v_i,"
                r"\qquad t = \note{vis}{\tangle{t}}"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 1.5, "min_value": 0, "max_value": 4, "step": 0.1, "digits": 1, "color": WEIGHT},
                "th": {"value": 60, "min_value": 0, "max_value": 360, "step": 5, "digits": 0, "color": STATE},
                "t": {"value": 4, "min_value": 1, "max_value": 4, "step": 1, "digits": 0, "color": MODEL,
                      "pixels_per_step": 14},
            },
            notes={
                "len": "query length: longer means sharper weights",
                "ang": "where the query points",
                "vis": "keys that the mask lets through",
            },
            theme="light",
        )
    )
    return (reader,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, reader):
    _v, _v0 = reader.values, reader.committed_values
    read = read_tokens(_v["r"], _v["th"], int(round(_v["t"])))
    _old = read_tokens(_v0["r"], _v0["th"], int(round(_v0["t"])))
    _keys, _values = demo_tokens()
    _length = float(np.hypot(*read["q"]))
    _theta = math.atan2(read["q"][1], read["q"][0])
    _rows = []
    for _i, (_k, _a, _seen, _val) in enumerate(zip(_keys, read["a"], read["visible"], _values)):
        # A label sits on the ray of its key, outside the largest key dot (18 px). A long query arrow near
        # that ray would cover the label, so the label then turns 22 degrees away from the arrow.
        _phi = math.atan2(_k[1], _k[0])
        _gap = math.remainder(_theta - _phi, 2.0 * math.pi)
        if _length > 3.0 and abs(_gap) < math.radians(12.0):
            _phi -= math.copysign(math.radians(22.0), _gap)
        _rows.append({"x": float(_k[0]), "y": float(_k[1]), "lx": 3.45 * math.cos(_phi), "ly": 3.45 * math.sin(_phi),
                      "key": f"k{_i + 1}", "value": f"v{_i + 1}", "v": float(_val), "a": float(_a),
                      "size": 4.0 + 14.0 * float(_a), "seen": bool(_seen)})
    _circle = [{"x": 2.5 * math.cos(_u), "y": 2.5 * math.sin(_u)} for _u in np.linspace(0.0, 2.0 * math.pi, 121)]
    _query = []
    if _length > 1e-9:
        # The q label sits beside the arrow, at most 1.55 along it: inside the key dots, away from the key labels.
        _side = np.array([-read["q"][1], read["q"][0]]) / _length
        _label = min(0.55, 1.55 / _length) * read["q"] + 0.3 * _side
        _query = [{"x": float(read["q"][0]), "y": float(read["q"][1]), "lx": float(_label[0]), "ly": float(_label[1])}]
    _query_old = [{"x": float(_old["q"][0]), "y": float(_old["q"][1])}] if np.hypot(*_old["q"]) > 1e-9 else []
    plane_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            r: { type: "identity" },
            x: { domain: [-4.2, 4.2], grid: true, label: null },
            y: { domain: [-4.2, 4.2], grid: true, label: null },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#cccccc" }),
                Plot.dot(keys.filter(d => !d.seen), { x: "x", y: "y", r: 5, stroke: "#aaaaaa", fill: "white", strokeWidth: 1.5 }),
                Plot.dot(keys.filter(d => d.seen), { x: "x", y: "y", r: "size", fill: "#147a68", fillOpacity: 0.85 }),
                Plot.arrow(before, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.arrow(query, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#246bce", strokeWidth: 3 }),
                Plot.text(keys.filter(d => d.seen), { x: "lx", y: "ly", text: "key", fill: "#147a68", fontSize: 13,
                                                      fontWeight: "bold", stroke: "white" }),
                Plot.text(keys.filter(d => !d.seen), { x: "lx", y: "ly", text: "key", fill: "#aaaaaa", fontSize: 13,
                                                       stroke: "white" }),
                Plot.text(query, { x: "lx", y: "ly", text: () => "q", fill: "#246bce", fontSize: 14, fontWeight: "bold",
                                   stroke: "white" }),
            ],
        })
        """,
        variables={"keys": _rows, "circle": _circle, "query": _query, "before": _query_old},
        width=330,
        height=330,
    )
    # The o label goes to the side of the black line away from the nearest visible value, so no stem crosses it.
    _visible_values = _values[read["visible"]]
    _nearest = float(_visible_values[np.argmin(np.abs(_visible_values - read["o"]))])
    stem_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 100], grid: true, label: "value v: position on the table (cm)" },
            y: { domain: [0, 1], grid: true, label: "weight a" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX(stems.filter(d => d.seen), { x: "v", y1: 0, y2: "a", stroke: "#a23b78", strokeWidth: 4 }),
                Plot.dot(stems.filter(d => d.seen), { x: "v", y: "a", fill: "#a23b78", r: 4 }),
                Plot.dot(stems.filter(d => d.seen), { x: "v", y: 0, fill: "#147a68", r: 5 }),
                Plot.dot(stems.filter(d => !d.seen), { x: "v", y: 0, stroke: "#aaaaaa", fill: "white", r: 5, strokeWidth: 1.5 }),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([output], { stroke: "#222222", strokeWidth: 2 }),
                Plot.text(stems, { x: "v", y: "a", text: "value", fill: "#444444", dy: -11, fontSize: 12, stroke: "white" }),
                Plot.text([output], { x: (d) => d, y: 0.93, text: () => "o", fill: "#222222", fontSize: 14, fontWeight: "bold",
                                      dx: 14 * side, stroke: "white" }),
            ],
        })
        """,
        variables={"stems": _rows, "output": read["o"], "before": _old["o"], "side": 1 if _nearest <= read["o"] else -1},
        width=440,
        height=330,
    )
    # round(x, 2) + 0.0 shows a score of -1e-16 (a key at a right angle to q) as 0.00, not as -0.00.
    _scores = ", ".join(f"{round(float(_s), 2) + 0.0:.2f}" if _seen else r"-\infty"
                        for _s, _seen in zip(read["scores"], read["visible"]))
    _weights = ", ".join(f"{_a:.2f}" for _a in read["a"])
    _sum = float(np.sum(read["a"]))
    mo.vstack(
        [
            reader,
            mo.hstack([plane_plot, stem_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Scores $s = ({_scores})$. Weights $a = ({_weights})$, with the sum ${_sum:.3f}$.
                The output is $o = \sum_i a_i v_i = {read["o"]:.1f}$ cm.
                Left: the blue query and the teal keys. A larger dot means a larger weight. The mask hides the gray keys.
                Right: a magenta stem of height $a_i$ stands at each value $v_i$. The black line is the output $o$.
                While you drag, dashed gray shows the query and the output at the start of the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (read,)


@app.cell(hide_code=True)
def _(mo, read):
    _keys, _values = demo_tokens()
    _angle = [math.degrees(math.atan2(_k[1], _k[0])) for _k in _keys]
    _seen = read["visible"]
    _t = int(np.sum(_seen))
    _gap = float(np.min(np.abs(_values[_seen] - read["o"])))
    if _t >= 2:
        _ratio = (
            rf"Now $a_1 / a_2 = {read['a'][0] / read['a'][1]:.3f}$ and "
            rf"$e^{{s_1 - s_2}} = {softmax_ratio(read['scores'][0], read['scores'][1]):.3f}$. "
            rf"The sum $\sum_j e^{{s_j}}$ over the {_t} visible keys is ${num(read['norm'])}$. "
            "A mask removes the hidden terms from this sum. Each visible weight grows, but the ratios stay the same."
        )
    else:
        _ratio = rf"Only key 1 is visible, so $a_1 = {read['a'][0]:.2f}$ and $o = v_1$."
    mo.md(rf"""
    **Analogy.** Each book in a library has a title (its key) and pages (its value).
    Your answer to a question mixes the pages of all books, most from the books whose titles match it.

    **Do.** Predict first, then drag to check:

    1. Set $r = 1.5$ and $\theta = 45^\circ$, between $k_1$ (${_angle[0]:.0f}^\circ$) and $k_2$ (${_angle[1]:.0f}^\circ$). Does $o$ land on an object?
    2. Set $\theta = {_angle[1]:.0f}^\circ$ and drag $r$ from 0 to 4. Where does $o$ start, and where does it end?
    3. Drag $t$ from 4 to 2. Does the ratio $a_1 / a_2$ change?

    **Observe.** {_ratio}
    The largest weight is ${float(np.max(read["a"])):.2f}$. Equal weights would be ${1.0 / _t:.2f}$ each.
    The nearest visible object is ${_gap:.1f}$ cm from $o = {read["o"]:.1f}$ cm.
    A weighted average always lies between the smallest and the largest visible value.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Why divide by $\sqrt{d}$

    Real attention heads are wider than the plane of section 1.
    The action expert in `models.py` gives each head the width `d_model / n_heads`.
    Take a query and a key with $d$ independent entries of mean 0 and variance 1.
    Each product $q_j k_j$ has variance 1, and the $d$ variances add: $\operatorname{Var}(q \cdot k) = d$.
    So the scores spread like $\sqrt{d}$. For most queries, the softmax then becomes almost one-hot: one key takes nearly all the weight.
    An almost one-hot softmax passes almost no gradient back to the scores.
    Only queries with two close top scores still pass a large one.
    The gradient factor $1 - \sum_i a_i^2$ is an upper bound on the gain of the softmax.
    The gain is the most that the softmax can stretch a gradient.
    The factor is 0 for one-hot weights and $1 - 1/n$ for $n$ equal weights.
    For equal weights, the real gain is only $1/n$.
    Equal weights fail too: the query selects nothing, and $o$ is the plain mean of the values.
    Division by $\sqrt{d}$ brings the variance back to 1 for every $d$. Vaswani et al. (2017) give this argument in footnote 4.

    Drag $\log_2 d$ and the scale power $p$ of the score $q \cdot k / d^{p}$.
    The power $p = 0$ means no scale, $p = 0.5$ is the transformer scale, and $p = 1$ divides by $d$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, NEUTRAL, TangleLatex, WEIGHT, mo):
    width_scale = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\log_2 d &= \note{mm}{\tangle{m}}, \qquad p = \note{pp}{\tangle{p}} \\"
                r"\operatorname{Var}(q \cdot k) &= \textstyle\sum_{j=1}^{d} "
                r"\note{cond}{\operatorname{Var}(q_j)\,\operatorname{Var}(k_j)} = d \\"
                r"\operatorname{Var}\big(q \cdot k \,/\, d^{\,p}\big) &= d^{\,1 - 2p}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 6, "min_value": 0, "max_value": 10, "step": 1, "digits": 0, "color": MODEL,
                      "pixels_per_step": 12},
                "p": {"value": 0.5, "min_value": 0, "max_value": 1, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "mm": "each step doubles $d$",
                "pp": "$0$: no scale, $0.5$: divide by $\\sqrt{d}$",
                "cond": {"text": "holds for independent entries with mean $0$", "side": "bottom", "color": NEUTRAL},
            },
            theme="light",
        )
    )
    return (width_scale,)


@app.cell(hide_code=True)
def _():
    samples = section2_samples()
    return (samples,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, samples, width_scale):
    _v, _v0 = width_scale.values, width_scale.committed_values
    _m, _p, _p0 = int(round(_v["m"])), float(_v["p"]), float(_v0["p"])
    _n = sizes()
    head = 2 ** _m
    # The curves stop at your d, so a drag of log2 d to the right shows each new point only after the prediction.
    _curve = []
    for _mm, _sample in samples.items():
        if _mm > _m:
            continue
        for _name, _pp in (("your p", _p), ("no scale", 0.0), ("before", _p0)):
            _curve.append({"m": _mm, "top": weight_stats(_sample["softmax"], _sample["d"], _pp)["top"], "curve": _name})
    now = weight_stats(samples[_m]["softmax"], head, _p)
    _band = [{"y": _mm, "x": _side * 2.0 * score_spread(2 ** _mm, _p), "side": str(_side)}
             for _side in (-1, 1) for _mm in range(11)]
    _band_old = [{"y": _mm, "x": _side * 2.0 * score_spread(2 ** _mm, _p0), "side": str(_side)}
                 for _side in (-1, 1) for _mm in range(11)]
    _dots = fan(samples, _p)
    _xmax = 1.1 * max(max(abs(_r["s"]) for _r in _dots), max(abs(_r["x"]) for _r in _band))
    fan_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-xmax, xmax], grid: true, label: "score q·k / dᵖ" },
            y: { domain: [-0.6, 10.6], ticks: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], tickFormat: (m) => 2 ** m,
                 label: "head width d" },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.dot(dots.filter(d => d.row !== now), { x: "s", y: "y", r: 2, fill: "#b45b1b", fillOpacity: 0.35 }),
                Plot.dot(dots.filter(d => d.row === now), { x: "s", y: "y", r: 3.2, fill: "#b45b1b" }),
                Plot.line(before, { x: "x", y: "y", z: "side", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(band, { x: "x", y: "y", z: "side", stroke: "#222222", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"dots": _dots, "band": _band, "before": _band_old, "now": _m, "xmax": _xmax},
        width=400,
        height=340,
    )
    top_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.3, 10.3], ticks: [0, 2, 4, 6, 8, 10], tickFormat: (m) => 2 ** m, label: "head width d" },
            y: { domain: [0, 1], grid: true, label: ylabel },
            marks: [
                Plot.ruleY([uniform], { stroke: "#bbbbbb" }),
                Plot.text([uniform], { x: -0.3, y: (d) => d, text: () => "equal weights", textAnchor: "start", dx: 3, dy: 11,
                                       fill: "#888888" }),
                Plot.line(curve.filter(d => d.curve === "before"), { x: "m", y: "top", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve.filter(d => d.curve === "no scale"), { x: "m", y: "top", stroke: "#444444", strokeWidth: 2 }),
                Plot.line(curve.filter(d => d.curve === "your p"), { x: "m", y: "top", stroke: "#a23b78", strokeWidth: 2.5 }),
                Plot.dot(curve.filter(d => d.curve === "your p"), { x: "m", y: "top", fill: "#a23b78", r: 2.5 }),
                Plot.dot([here], { x: "m", y: "top", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "here": {"m": _m, "top": now["top"]}, "uniform": 1.0 / _n["keys"],
                   "ylabel": f"mean top weight of {_n['keys']} keys"},
        width=400,
        height=340,
    )
    mc = monte_carlo_variance(samples[_m]["pairs"], head, _p)
    mo.vstack(
        [
            width_scale,
            mo.hstack([fan_plot, top_plot], justify="start", gap=1),
            mo.md(
                rf"""
                At $d = {head}$, {_n["pairs"]:,} random pairs give the variance ${num(mc)}$ for $q \cdot k / d^{{p}}$.
                Its standard error is ${num(variance_standard_error(head, _p, _n["pairs"]))}$.
                The formula $d^{{1-2p}}$ gives ${num(scaled_variance(head, _p))}$.
                For {_n["queries"]:,} random queries, the top weight of {_n["keys"]} keys averages ${now["top"]:.2f}$.
                Equal weights would be ${num(1.0 / _n["keys"])}$ each.
                The gradient factor $1 - \sum_i a_i^2$, an upper bound on the gain, averages ${now["grad"]:.2f}$.
                Equal weights give its largest value, ${1.0 - 1.0 / _n["keys"]:.2f}$, but their real gain is only ${num(1.0 / _n["keys"])}$.
                Left: each orange dot is $q \cdot k / d^{{p}}$ for one random pair, {_n["dots"]} pairs in each row.
                The black lines mark 2 standard deviations of the formula. Bold dots: your $d$.
                Right: magenta for your $p$, dark gray for no scale ($p = 0$), up to your $d$.
                While you drag, dashed gray shows the black lines and the magenta curve at the start of the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return head, now


@app.cell(hide_code=True)
def _(head, mo, now, width_scale):
    _p = float(width_scale.values["p"])
    _n = sizes()
    mo.md(rf"""
    **Analogy.** After $d$ random steps of size 1, left or right, you are about $\sqrt{{d}}$ steps from the start.
    The scale $1/\sqrt{{d}}$ measures each walk in units of its typical distance.

    **Do.** Predict first, then drag to check:

    1. Set $p = 0$. Drag $\log_2 d$ from 4 to 6, so $d$ grows four times. How much wider does the bold row get?
    2. Keep $p = 0$ and drag $\log_2 d$ to 10. Which top weight do you expect?
    3. Set $p = 1$ at the same $d$. What do the weights look like now? Which key does the query select?

    **Observe.** At $d = {head}$ the raw scores have the variance ${num(dot_variance(head))}$ and the spread
    ${num(score_spread(head, 0.0))}$. With $p = {_p:.2f}$ the spread is ${num(score_spread(head, _p))}$.
    Each doubling of $d$ multiplies the raw spread by ${score_spread(2 * head, 0.0) / score_spread(head, 0.0):.3f}$.
    Only $p = 0.5$ keeps the spread at 1 for every $d$.
    Here the top weight is ${now["top"]:.2f}$ and the gradient factor is ${now["grad"]:.2f}$.
    A top weight near 1 means almost no gradient through the softmax.
    A top weight near ${num(1.0 / _n["keys"])}$ means the query selects nothing.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: weights, masks and the matrix form": mo.md(r"""
            Every $e^{s_i}$ is positive, so every $a_i > 0$. The sum is $\sum_i a_i = \sum_i e^{s_i} / \sum_j e^{s_j} = 1$.
            So $o = \sum_i a_i v_i$ is a weighted average. It lies between the smallest and the largest value.

            The ratio of two weights is $a_i / a_j = e^{s_i} / e^{s_j} = e^{s_i - s_j}$. No other key enters it.
            A mask sets $s_i = -\infty$, so $e^{s_i} = 0$. The other weights share the freed weight in their old ratios.
            One number $c$ added to all scores multiplies the numerator and the denominator by $e^c$, so no weight changes.
            The code therefore subtracts the largest score first, and no exponential overflows.

            For many queries, $S = Q K^\top / \sqrt{d}$ holds the scores $S_{ij} = q_i \cdot k_j / \sqrt{d}$.
            The softmax of row $i$ gives the weights of query $i$. Row $i$ of $A V$ is $\sum_j A_{ij} v_j$: the output of query $i$.
            The tests `test_matrix_form_equals_a_loop_over_queries` and `test_mask_hides_keys_and_keeps_ratios` check these steps.
            The test `test_softmax_is_shift_invariant_and_does_not_overflow` checks the shift.
            The test `test_section1_matches_the_closed_form` checks the scores, weights and output of section 1.
            """),
            "Derivation: the variance of a dot product": mo.md(r"""
            Write $q \cdot k = \sum_{j=1}^{d} q_j k_j$. The entries are independent, with mean 0 and variance 1.

            1. Each term has the mean $E[q_j]\,E[k_j] = 0$.
            2. Each term has the variance $E[q_j^2 k_j^2] = E[q_j^2]\,E[k_j^2] = 1$.
            3. Terms with different $j$ are independent, so the variances add: $\operatorname{Var}(q \cdot k) = d$.
            4. Division by $d^p$ divides the variance by $d^{2p}$: $d / d^{2p} = d^{1-2p}$. Only $p = 1/2$ gives 1 for every $d$.

            Source of these sums: Wasserman, *All of Statistics* (2004), chapter 3.
            The test `test_dot_variance_exact_for_random_signs` counts all sign patterns of short vectors.
            The test `test_dot_variance_monte_carlo` samples Gaussian entries.

            A second view fixes the query $q$ and draws the keys with $N(0, 1)$ entries.
            Each score $q \cdot k_i$ is then a sum of independent normal terms $q_j k_{ij}$: normal, with the variance $|q|^2$.
            Different keys are independent, so their scores are independent too.
            Then draw the query too, with $N(0, 1)$ entries.
            Its squared length $|q|^2$, a sum of $d$ squared standard normal numbers, is chi-square with $d$ degrees of freedom.
            Its mean is $d$. Source of these facts: Wasserman, *All of Statistics* (2004), chapter 2.
            The right plot of section 2 and the teach back use this view.
            They draw $|q|^2$ and the scores, without $d$-dimensional vectors.
            The tests `test_top_weight_matches_an_independent_sampler` and `test_key_gradient_matches_real_vectors` compare this view with real vectors.

            The standard error of section 2 needs the fourth moment. Write $x_j = q_j k_j$ and expand $(\sum_j x_j)^4$.
            Only the terms $x_j^4$ and $x_j^2 x_l^2$ with $j \neq l$ have a mean other than 0.
            Gaussian entries have $E[q_j^4] = 3$ (Isserlis 1918, Biometrika 12).
            So $E[x_j^4] = 9$ and $E[(q \cdot k)^4] = 9d + 3d(d-1) = 3d^2 + 6d$.
            So one squared score has the variance $2d^2 + 6d$.
            The mean of $n$ independent squared scores has the variance $(2d^2 + 6d)/n$ (Owen 2013, chapter 2).
            Its square root $\sqrt{(2d^2 + 6d)/n}$ is the standard error. For $q \cdot k / d^p$, divide it by $d^{2p}$.
            The test `test_standard_error_from_the_exact_fourth_moment` checks this with exact Gauss-Hermite quadrature.
            """),
            "Derivation: the gradient through the softmax and on to q and k": mo.md(r"""
            Differentiate $a_i = e^{s_i} / \sum_k e^{s_k}$ with the quotient rule
            (Bishop, *Pattern Recognition and Machine Learning*, 2006, section 4.3.4, equation 4.106):

            $$\frac{\partial a_i}{\partial s_j} = a_i\,(\delta_{ij} - a_j), \qquad J = \operatorname{diag}(a) - a\,a^\top.$$

            If one weight is 1 and the others are 0, every entry of $J$ is 0.
            The gradient of the scores is $J$ times the gradient of the weights, so it vanishes too.
            The trace $\sum_i \partial a_i / \partial s_i = 1 - \sum_i a_i^2$ is the gradient factor of section 2.
            $J$ is positive semidefinite: $x^\top J x = \sum_i a_i x_i^2 - (\sum_i a_i x_i)^2$ is a variance, so it is never negative.
            All eigenvalues of $J$ are then at least 0. So the largest one, $\lambda_{\max}$, is at most their sum, the trace.
            $J$ is symmetric, so $|\partial L / \partial s| = |J\, \partial L / \partial a| \le \lambda_{\max}\, |\partial L / \partial a| \le (1 - \sum_i a_i^2)\, |\partial L / \partial a|$.
            So $\lambda_{\max}$ is the gain of section 2, and the gradient factor is only an upper bound on it.
            For $n$ equal weights, $J = (I - \mathbf{1}\mathbf{1}^\top / n) / n$ gives $\lambda_{\max} = 1/n$, while the trace is $1 - 1/n$.
            For two tied keys and no other weight, both are $1/2$.
            So a query with two close top scores keeps a large gain, even when the other weights vanish.

            The chain rule carries the score gradient on to $q$ and $k_i$. With $s_i = q \cdot k_i / d^{p}$:

            $$\frac{\partial L}{\partial q} = \sum_i \frac{\partial L}{\partial s_i}\,\frac{k_i}{d^{p}}, \qquad \frac{\partial L}{\partial k_i} = \frac{\partial L}{\partial s_i}\,\frac{q}{d^{p}}.$$

            So all keys of one query together get a key gradient of the length $|\partial L / \partial s|\,|q| / d^{p}$.
            The mean of $|q|^2$ is $d$, so the root mean square of $|q| / d^{p}$ is $d^{1/2 - p}$: the score spread.
            Each $|k_i| / d^{p}$ has the same root mean square, so the step to $q$ has about the same factor.
            Without the scale, this factor is $\sqrt{d}$ times larger.
            It also multiplies the large score gradients of queries with two close top scores.
            The teach back needs $\partial L / \partial a$. The output $o = \sum_i a_i v_i$ gives $\partial L / \partial a_i = v_i \cdot \partial L / \partial o$.
            For values with independent $N(0, 1)$ entries, these are independent normal numbers.
            The teach back draws them with mean 0 and variance 1.

            The test `test_softmax_jacobian_matches_finite_differences` compares $J$ with central differences.
            It also checks the bound and the two closed forms of the gain.
            The test `test_chain_rule_matches_finite_differences` checks both chain-rule formulas and the key gradient.
            The test `test_key_gradient_matches_real_vectors` compares the key gradients of the second view with real vectors.
            The test `test_top_weight_matches_an_independent_sampler` checks the top weights of section 2.
            The test `test_weight_stats_matches_an_explicit_softmax` checks the top weight and the gradient factor for each $p$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo, samples):
    _n = sizes()
    # The colleague's head widths, d = 2^6 and d = 2^8. The question and the answer both use them.
    _m_old, _m_new = 6, 8
    _d_old, _d_new = 2 ** _m_old, 2 ** _m_new
    _old = weight_stats(samples[_m_old]["softmax"], _d_old, 0.5)
    _new = weight_stats(samples[_m_new]["softmax"], _d_new, 0.0)
    _old_grad = gradient_stats(samples[_m_old]["softmax"], samples[_m_old]["length"], samples[_m_old]["upstream"],
                               _d_old, 0.5)
    _new_grad = gradient_stats(samples[_m_new]["softmax"], samples[_m_new]["length"], samples[_m_new]["upstream"],
                               _d_new, 0.0)
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** A colleague widens each head from $d = {_d_old}$ to $d = {_d_new}$ and removes the $1/\sqrt{{d}}$.
            What happens to the spread of the scores, to the weights and to the training? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"""
                        The variance of the scores grows from ${num(scaled_variance(_d_old, 0.5))}$ to ${num(scaled_variance(_d_new, 0.0))}$,
                        so the spread grows from ${num(score_spread(_d_old, 0.5))}$ to ${num(score_spread(_d_new, 0.0))}$.
                        For most queries, the softmax becomes almost one-hot.
                        Over {_n["queries"]:,} random queries, the top weight of {_n["keys"]} keys rises from about ${_old["top"]:.2f}$ to ${_new["top"]:.2f}$.
                        For a random upstream gradient, the median score gradient $|\partial L / \partial s|$ falls from ${num(_old_grad["score"])}$ to ${num(_new_grad["score"])}$.
                        So most queries send almost no gradient back through the softmax.
                        A few queries with two close top scores still send large gradients.
                        On the way to the keys, the chain rule multiplies each score gradient by $q / d^{{p}}$.
                        The root mean square of $|q| / d^{{p}}$ is the score spread, ${num(score_spread(_d_new, 0.0))}$ instead of ${num(score_spread(_d_old, 0.5))}$.
                        So the gradient that reaches the keys becomes uneven: small for most queries, large for a few.
                        Its median falls from ${num(_old_grad["key"])}$ to ${num(_new_grad["key"])}$, but its root mean square grows from ${num(_old_grad["key_rms"])}$ to ${num(_new_grad["key_rms"])}$.
                        With the $1/\sqrt{{d}}$, the variance stays ${num(scaled_variance(_d_new, 0.5))}$ at $d = {_d_new}$ too.
                        """
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the last two derivations.
            Then read Vaswani et al. (2017), "Attention Is All You Need", arXiv:1706.03762, section 3.2.1 and footnote 4.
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
