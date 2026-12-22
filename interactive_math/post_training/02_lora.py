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
def lora_params(rank, d_in, d_out):
    """Trained numbers of one adapter: A has rank x d_in entries, and B has d_out x rank entries."""
    return rank * (d_in + d_out)


@app.function
def break_even_rank(d_in, d_out):
    """The rank at which the adapter holds as many numbers as the full matrix: d_in d_out / (d_in + d_out)."""
    return d_in * d_out / (d_in + d_out)


@app.function
def stored_numbers(versions, rank, d_in, d_out):
    """Numbers to store for N fine-tuned versions of one matrix: (N full copies, one frozen base and N adapters)."""
    return versions * d_in * d_out, d_in * d_out + versions * lora_params(rank, d_in, d_out)


@app.function
def lora_gradients(G, A, B, scale):
    """(dL/dA, dL/dB) for W' = W + scale B A, with G = dL/dW': scale B^T G and scale G A^T."""
    return scale * B.T @ G, scale * G @ A.T


@app.function
def first_step_delta(G, A, eta, scale):
    """Change of W' after one SGD step from B = 0: dW = scale dB A = -eta scale^2 G A^T A.

    G = dL/dW' has the shape (d_out, d_in), A has the shape (rank, d_in).
    """
    return -eta * scale**2 * G @ A.T @ A


@app.function
def first_step_delta_adam(G, A, eta, scale, eps=1e-8):
    """Change of W' after one Adam step from B = 0. With bias correction, the first step is eta g / (|g| + eps)."""
    g = scale * G @ A.T
    return scale * (-eta * g / (np.abs(g) + eps)) @ A


@app.function
def adam_step_rms(rank, d_in, d_out, eta, scale):
    """Root mean square Frobenius norm of the first Adam step over random A with entries N(0, 1 / d_in) and eps = 0.

    Each output row adds r random rows with a sign: r + r (r - 1) 2 / (pi d_in). It is near sqrt(r) for r << d_in.
    """
    return eta * scale * math.sqrt(d_out * (rank + rank * (rank - 1) * 2.0 / (math.pi * d_in)))


@app.function
def toy_layer(size=64, seed=0):
    """A seeded toy layer: the gradient G (Frobenius norm 1) and the rows of A for the largest rank.

    G has singular values 0.8^i, so a few directions carry most of it. A has entries N(0, 1 / size):
    the expected squared length of each row is 1. An adapter of rank r uses the first r rows.
    """
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.normal(size=(size, size)))[0]
    V = np.linalg.qr(rng.normal(size=(size, size)))[0]
    G = (U * 0.8 ** np.arange(size)) @ V.T
    return G / np.linalg.norm(G), rng.normal(0.0, 1.0 / math.sqrt(size), (size, size))


@app.function
def cosine(X, Y):
    """Cosine of the angle between two matrices, read as long vectors."""
    return float(np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y)))


@app.function
def train_adapter(D, A0, eta, alpha, steps, rule):
    """Descend 0.5 ||s B A - D||^2 from B = 0 with s = alpha / rank. Returns the correction s B A after each step.

    rule "sgd" or "adam". Adam follows Algorithm 1 of the paper with eps = 0 (0 / 0 counts as 0).
    """
    s = alpha / A0.shape[0]
    P = [A0.copy(), np.zeros((D.shape[0], A0.shape[0]))]
    m, v = [np.zeros_like(x) for x in P], [np.zeros_like(x) for x in P]
    out = []
    for t in range(1, steps + 1):
        grads = lora_gradients(s * P[1] @ P[0] - D, P[0], P[1], s)
        for i, g in enumerate(grads):
            if rule == "sgd":
                P[i] = P[i] - eta * g
                continue
            m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g * g
            mhat, vhat = m[i] / (1.0 - 0.9**t), v[i] / (1.0 - 0.999**t)
            P[i] = P[i] - eta * np.divide(mhat, np.sqrt(vhat), out=np.zeros_like(g), where=vhat > 0)
        out.append(s * P[1] @ P[0])
    return out


@app.function
def decaying_spectrum(decay, size=64):
    """Singular values s_i = decay^(i - 1) of the wanted change, for i = 1 to size."""
    return float(decay) ** np.arange(size)


@app.function
def kept_share(singular_values, rank):
    """Share of the squared norm that the best rank-r approximation keeps: sum_{i <= r} s_i^2 / sum_i s_i^2."""
    s2 = np.sort(np.asarray(singular_values, dtype=float))[::-1] ** 2
    return float(s2[:rank].sum() / s2.sum())


@app.function
def rank_for_share(singular_values, share):
    """The smallest rank that keeps at least this share of the squared norm."""
    return next(r for r in range(1, len(singular_values) + 1) if kept_share(singular_values, r) >= share - 1e-12)


@app.function
def service_defaults():
    """Defaults and limits of the documentation: LoraConfig in the API reference, and the page on LoRA."""
    return {"rank": 32, "alpha": 64, "max_alpha": 128, "sessions": 5}


@app.function
def paper_table6():
    """LoRA paper, Table 6: validation accuracy in % on WikiSQL (+-0.5 %) with adapters on W_q and W_v, by rank."""
    return {1: 73.4, 2: 73.3, 4: 73.7, 8: 73.8, 64: 73.5}


@app.function
def teach_back_case():
    """The question: the rank doubles and alpha stays, on a square matrix."""
    return {"rank": 32, "new_rank": 64, "alpha": 64, "size": 4096}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the weight matrix of a layer with a LoRA adapter. What is frozen, and what trains?",
         "W' = W + (alpha / r) B A. W is frozen. A (r x $d_{\\mathrm{in}}$) and B ($d_{\\mathrm{out}}$ x r) train."),
        ("How many numbers does a LoRA adapter train, and from which rank on does it save nothing?",
         "r ($d_{\\mathrm{in}}$ + $d_{\\mathrm{out}}$). It reaches the $d_{\\mathrm{in}}$ $d_{\\mathrm{out}}$ of the full matrix at r = $d_{\\mathrm{in}}$ $d_{\\mathrm{out}}$ / ($d_{\\mathrm{in}}$ + $d_{\\mathrm{out}}$)."),
        ("Why does B start at zero and A at random values?",
         "B = 0 makes W' = W at the start. A must not be zero too, because then both gradients are zero for ever."),
        ("Which of A and B gets a gradient in the first step?",
         "Only B: dL/dB = s G $A^{\\top}$. dL/dA = s $B^{\\top}$ G is zero while B = 0."),
        ("How does the first change of W' scale with s = alpha / r, for SGD and for Adam?",
         "SGD: with $s^{2}$, because the gradient of B has one factor s and the product s B A has a second one. "
         "Adam: with s, because it normalises the gradient."),
        ("Why does a larger lora_alpha alone act like a higher learning rate?",
         "The first Adam step of W' is proportional to eta * alpha / r. Twice alpha gives the same first step as twice eta."),
        ("The rank goes up, and alpha stays. What happens to the scale and to the first Adam step?",
         "The scale alpha / r falls with 1 / r. The first step falls with about 1 / sqrt(r), because r random rows add up."),
        ("How well can an adapter of rank r copy a wanted change D of the weights?",
         "At best it keeps the share $\\sum_{i<=r}$ $s_{i}^{2}$ / $\\sum_{i}$ $s_{i}^{2}$ of the squared norm of D (Eckart-Young). "
         "The scale alpha / r does not change this limit."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Thin product: rank at most r",
         "A $d_{\\mathrm{out}}$ x r matrix times an r x $d_{\\mathrm{in}}$ matrix gives a $d_{\\mathrm{out}}$ x $d_{\\mathrm{in}}$ matrix. Its rank is at most r."),
        ("T2", "Gradient: loss change per weight",
         "The gradient G holds, for each weight, the change of the loss per small change of that weight."),
        ("T3", "SGD steps against the gradient",
         "Gradient descent (SGD) changes each trained number by minus the learning rate times its gradient."),
        ("T4", "Adam divides by gradient size",
         "Adam divides the bias-corrected running mean of each gradient entry by the root of the bias-corrected "
         "running mean of its square, plus a small constant eps."),
        ("T5", "Every matrix has an SVD",
         "Every matrix is a sum of rank-one terms $s_{i}$ $u_{i}$ $v_{i}^{\\top}$, with orthonormal $u_{i}$ and $v_{i}$ and $s_{i}$ >= 0."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Adapter: few numbers, shared base", ["T1"]),
        ("G", "Only B moves at first", ["T2"]),
        ("P", "Speed: SGD s squared, Adam s", ["G", "T3", "T4"]),
        ("C", "Capacity: top r singular values", ["T1", "T5"]),
        ("R", "Choose rank and alpha", ["S", "P", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A has 2 rows and 5 columns. B has 4 rows and 2 columns. What shape has the product B A?",
         "4 x 5", ["2 x 2", "5 x 4"],
         "B A takes the rows of B and the columns of A: 4 x 5. "
         "The inner size 2 must match, and it disappears from the result. "
         "The answer 2 x 2 keeps the inner size, and 5 x 4 swaps the order. "
         "If this was new, read [Linear maps](../foundations/01_linear_maps.py), section 1."),
        ("footing", "A weight has the gradient 2, and the learning rate is 0.1. How does one step of gradient descent change it?",
         "-0.2", ["+0.2", "-2", "-0.1"],
         "Gradient descent moves against the gradient by the learning rate times the gradient: -0.1 x 2 = -0.2. "
         "The answer +0.2 moves uphill. The answer -2 forgets the learning rate. "
         "If this was new, read [Supervised fine-tuning](01_sft_masked_cross_entropy.py), section 2."),
        ("footing", "A matrix has the singular values 3, 2 and 1. What squared error does its best rank-1 approximation leave?",
         "5", ["3", "1", "9"],
         r"The best rank-1 approximation keeps $s_1 = 3$ and drops the rest: $2^2 + 1^2 = 5$. "
         "The answer 3 adds the dropped singular values without squaring them. "
         "The answer 9 drops the largest one instead of the smallest. "
         "If this was new, read [SVD and low rank](../math_for_robotics/07_svd_low_rank.py), section 1."),
        (1, "A square matrix has 4096 inputs and 4096 outputs. How many numbers does an adapter of rank 32 train?",
         "262,144", ["131,072", "16,777,216", "1,024"],
         r"The adapter trains $r\,(d_{in} + d_{out}) = 32 \cdot 8192 = 262{,}144$ numbers: 1.56 % of the matrix. "
         "The answer 131,072 counts only A. The answer 16,777,216 is the full matrix, and 1,024 is r squared."),
        (1, "Up to which rank does an adapter on a 256 x 256 matrix hold fewer numbers than the matrix?",
         "Below 128", ["Below 256", "Below 16", "Below 64"],
         r"The sizes are equal at $r = d_{in} d_{out} / (d_{in} + d_{out}) = 128$: half the width of a square matrix. "
         "The answer 256 compares the rank with the width, but the adapter has two thin matrices, not one."),
        (2, "You double alpha and keep the rank. By which factor does the first Adam step of W' grow?",
         "2", ["4", "1", "1.41"],
         "Adam divides the gradient by its own size (T4), as long as eps is far below that size. "
         "So only the factor s of the product s B A remains. "
         "The answer 4 is the rule of SGD, where s counts twice. The answer 1 forgets the s in the product."),
        (2, "At the start B = 0. Which of the two matrices gets a gradient that is not zero?",
         "Only B", ["Only A", "Both A and B", "Neither of them"],
         r"The gradient of $A$ is $s\, B^\top G$, and it is zero while $B = 0$. The gradient of $B$ is $s\, G A^\top$. "
         "A random A makes it nonzero. If A also started at zero, neither would ever move."),
        (3, "The wanted change has 64 equal singular values. Which share of its squared norm can rank 16 keep?",
         "25 %", ["6.25 %", "100 %", "50 %"],
         "With equal singular values, each one carries 1/64 of the squared norm, so rank 16 keeps 16/64 = 25 % (T5). "
         "The answer 6.25 % squares the ratio 16/64. The answer 100 % forgets that a product of rank 16 has rank 16 at most (T1)."),
        (3, "You double alpha at a fixed rank. What happens to the share that the best adapter can copy?",
         "It stays the same", ["It doubles", "It falls to half"],
         "B can take any size, so the best adapter rescales B by r / alpha (last derivation). "
         "Alpha changes the speed of training, not the limit of rank r."),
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
def test_adapter_size_counts_the_entries():
    # Count the entries of real arrays. Then scan the ranks: the adapter is smaller exactly below the break-even rank.
    for r, d_in, d_out in [(1, 5, 3), (4, 16, 8), (32, 64, 64)]:
        assert lora_params(r, d_in, d_out) == np.zeros((r, d_in)).size + np.zeros((d_out, r)).size
        smaller = [k for k in range(1, 200) if np.zeros((k, d_in)).size + np.zeros((d_out, k)).size < d_in * d_out]
        assert smaller == [k for k in range(1, 200) if k < break_even_rank(d_in, d_out)]


@app.function
def test_an_adapter_has_r_squared_redundant_numbers():
    # The Jacobian of the map (A, B) -> B A at a random point, one unit change after the other. Its rank is the number
    # of independent directions that the product can move in: r (d_in + d_out) - r^2.
    rng = np.random.default_rng(0)
    for r, d_in, d_out in [(1, 6, 5), (2, 7, 5), (3, 6, 6)]:
        A, B = rng.normal(size=(r, d_in)), rng.normal(size=(d_out, r))
        rows = []
        for k in range(A.size):
            rows.append((B @ np.eye(A.size)[k].reshape(A.shape)).ravel())
        for k in range(B.size):
            rows.append((np.eye(B.size)[k].reshape(B.shape) @ A).ravel())
        assert np.linalg.matrix_rank(np.array(rows), tol=1e-9) == lora_params(r, d_in, d_out) - r * r


@app.function
def test_stored_numbers_match_a_list_of_arrays():
    for n, r, d_in, d_out in [(1, 2, 8, 6), (5, 2, 8, 6), (7, 4, 16, 16)]:
        copies = [np.zeros((d_out, d_in)) for _ in range(n)]
        shared = [np.zeros((d_out, d_in))] + [x for _ in range(n) for x in (np.zeros((r, d_in)), np.zeros((d_out, r)))]
        assert stored_numbers(n, r, d_in, d_out) == (sum(x.size for x in copies), sum(x.size for x in shared))


@app.function
def test_merged_weights_give_the_same_output():
    # One matrix W + s B A against two paths: the frozen W, and B after A.
    rng = np.random.default_rng(1)
    W, A, B, x = rng.normal(size=(6, 9)), rng.normal(size=(2, 9)), rng.normal(size=(6, 2)), rng.normal(size=9)
    merged = np.array([sum((W[i, j] + 1.5 * sum(B[i, k] * A[k, j] for k in range(2))) * x[j] for j in range(9)) for i in range(6)])
    assert np.allclose(merged, W @ x + 1.5 * (B @ (A @ x)), atol=1e-12)


@app.function
def test_gradients_match_finite_differences():
    # The loss is a nonlinear function of W': sum log cosh(W' X - Y). Its gradient G with respect to W' is also a
    # finite difference, so no formula of this notebook enters the reference values.
    rng, d, s = np.random.default_rng(2), 1e-5, 1.7
    W, X, Y = rng.normal(size=(4, 5)), rng.normal(size=(5, 7)), rng.normal(size=(4, 7))
    A = rng.normal(size=(2, 5))

    def loss(M):
        return float(np.sum(np.log(np.cosh(M @ X - Y))))

    def numeric(f, M):
        g = np.zeros_like(M)
        for k in np.ndindex(*M.shape):
            e = np.zeros_like(M)
            e[k] = d
            g[k] = (f(M + e) - f(M - e)) / (2.0 * d)
        return g

    for B in (np.zeros((4, 2)), rng.normal(size=(4, 2))):
        G = numeric(loss, W + s * B @ A)
        want = numeric(lambda M: loss(W + s * B @ M), A), numeric(lambda M: loss(W + s * M @ A), B)
        for have, reference in zip(lora_gradients(G, A, B, s), want):
            assert np.allclose(have, reference, atol=1e-7)
        if not B.any():
            assert np.all(want[0] == 0.0) and np.abs(want[1]).max() > 1e-2   # B = 0: only B moves
            # One SGD step with the numeric gradients. The change of W' must be first_step_delta.
            A1, B1 = A - 0.01 * want[0], B - 0.01 * want[1]
            assert np.allclose(s * B1 @ A1, first_step_delta(G, A, 0.01, s), atol=1e-8)
    both_zero = lora_gradients(G, np.zeros_like(A), np.zeros((4, 2)), s)
    assert not both_zero[0].any() and not both_zero[1].any()                 # A = B = 0 never starts to learn


@app.function
def test_sgd_scales_with_s_squared_and_adam_with_s():
    # Full training loops with m, v and the bias correction, stopped after one step. Doubling alpha at a fixed rank
    # doubles s. The SGD step must grow by 4, and the Adam step by 2.
    G, rows = toy_layer(size=16, seed=3)
    for r in (1, 4, 16):
        for rule, factor, closed in (("sgd", 4.0, first_step_delta), ("adam", 2.0, first_step_delta_adam)):
            one, two = [train_adapter(-G, rows[:r], 1e-3, alpha, 1, rule)[0] for alpha in (8.0, 16.0)]
            assert abs(np.linalg.norm(two) / np.linalg.norm(one) - factor) < 1e-9
            # From B = 0 the gradient of 0.5 ||s B A - D||^2 with respect to W' is -D = G. The loop uses eps = 0.
            # The closed form with eps = 1e-8 differs a little in entries where the gradient is small.
            assert np.allclose(one, closed(G, rows[:r], 1e-3, 8.0 / r), rtol=0.0, atol=1e-4 * np.abs(one).max())


@app.function
def test_alpha_acts_like_a_learning_rate_and_a_start_scale():
    # alpha -> c alpha gives the same path of s B A as A0 -> sqrt(c) A0 with eta -> sqrt(c) eta (Adam) or c eta (SGD).
    # The two runs use different numbers in every step, and they must agree after each of 40 steps.
    D, rows = toy_layer(size=12, seed=4)
    for c in (0.5, 2.0, 3.0):
        for rule, factor in (("adam", math.sqrt(c)), ("sgd", c)):
            a = train_adapter(D, rows[:3], 0.02, 6.0 * c, 40, rule)
            b = train_adapter(D, math.sqrt(c) * rows[:3], 0.02 * factor, 6.0, 40, rule)
            assert max(float(np.abs(x - y).max()) for x, y in zip(a, b)) < 1e-9
            assert float(np.abs(a[-1]).max()) > 1e-3


@app.function
def test_first_adam_step_grows_with_the_root_of_the_rank():
    # 400 seeded draws of A per rank. Over 2,000 draws, the squared norm has a relative standard deviation of 0.21 or
    # less at these ranks, so the mean of 400 draws has a relative standard error of 0.0105 or less. The tolerance 0.08
    # is more than 7 standard errors: a false failure has a probability below 1e-10.
    rng = np.random.default_rng(5)
    G = rng.normal(size=(32, 48))
    for r in (1, 4, 16, 48):
        squares = [np.linalg.norm(first_step_delta_adam(G, rng.normal(0.0, 1.0 / math.sqrt(48), (r, 48)), 0.01, 2.0, eps=0.0)) ** 2
                   for _ in range(400)]
        assert abs(float(np.mean(squares)) / adam_step_rms(r, 48, 32, 0.01, 2.0) ** 2 - 1.0) < 0.08
    # A real layer has r << d_in. There, alpha / sqrt(r) keeps the size of the step within 1 %.
    sizes = [adam_step_rms(r, 4096, 4096, 1e-4, 64.0 / math.sqrt(r)) for r in (1, 8, 32, 64)]
    assert max(sizes) / min(sizes) < 1.01


@app.function
def test_no_adapter_beats_the_singular_values():
    # Alternating least squares from a random start: solve for B with A fixed, then for A with B fixed. The fit must
    # reach the share of kept_share, and no random adapter with its best B may beat it.
    rng = np.random.default_rng(6)
    for decay, r in [(0.6, 2), (0.8, 3), (0.95, 4)]:
        s = decaying_spectrum(decay, 10)
        U, V = [np.linalg.qr(rng.normal(size=(10, 10)))[0] for _ in range(2)]
        D, A = (U * s) @ V.T, rng.normal(size=(r, 10))
        shares = []
        for _ in range(400):
            B = np.linalg.lstsq(A.T, D.T, rcond=None)[0].T
            shares.append(1.0 - np.linalg.norm(D - B @ A) ** 2 / np.linalg.norm(D) ** 2)
            A = np.linalg.lstsq(B, D, rcond=None)[0]
        assert max(shares) <= kept_share(s, r) + 1e-12
        assert abs(shares[-1] - kept_share(s, r)) < 1e-9


@app.function
def test_kept_share_of_a_geometric_spectrum():
    # Geometric series: (1 - q^(2r)) / (1 - q^(2n)). A flat spectrum keeps r / n.
    for decay in (0.5, 0.8, 0.97):
        for r in (1, 5, 64):
            assert abs(kept_share(decaying_spectrum(decay), r) - (1 - decay ** (2 * r)) / (1 - decay**128)) < 1e-12
    assert abs(kept_share(decaying_spectrum(1.0), 16) - 0.25) < 1e-12
    for decay in (0.6, 0.9, 1.0):
        # Solve the series for r, and round up. The 1e-9 removes the rounding error of an exact integer.
        series = 0.9 * 64 if decay == 1.0 else math.log(1 - 0.9 * (1 - decay**128)) / (2 * math.log(decay))
        assert rank_for_share(decaying_spectrum(decay), 0.9) == math.ceil(series - 1e-9)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is exact arithmetic or linear algebra, so no check can fail by chance.
    # Footing: the shape 4 x 5; one SGD step -0.2 (a 1 x 1 layer with A = 1 and s = 1); the rank-1 error 2^2 + 1^2 = 5.
    assert (np.ones((4, 2)) @ np.ones((2, 5))).shape == (4, 5)
    assert abs(float(first_step_delta(np.array([[2.0]]), np.array([[1.0]]), 0.1, 1.0)[0, 0]) + 0.2) < 1e-12
    U, s, Vt = np.linalg.svd(np.diag([3.0, 2.0, 1.0]))
    assert abs(float(np.linalg.norm(np.diag([3.0, 2.0, 1.0]) - s[0] * np.outer(U[:, 0], Vt[0])) ** 2) - 5.0) < 1e-12
    assert abs(14.0 * (1.0 - kept_share([3.0, 2.0, 1.0], 1)) - 5.0) < 1e-12
    # Section 1: 262,144 trained numbers (1.56 % of 16,777,216; A alone has 131,072); the break-even rank 128 of 256 x 256.
    assert lora_params(32, 4096, 4096) == 262_144 and 32 * 4096 == 131_072 and 4096 * 4096 == 16_777_216
    assert round(100.0 * lora_params(32, 4096, 4096) / 4096**2, 2) == 1.56 and break_even_rank(256, 256) == 128.0
    # Section 2: twice alpha gives the first Adam step times 2 and the first SGD step times 4. At B = 0 only B moves.
    G, rows = toy_layer(size=16, seed=3)
    for rule, factor in (("adam", 2.0), ("sgd", 4.0)):
        one, two = [train_adapter(-G, rows[:4], 1e-3, alpha, 1, rule)[0] for alpha in (8.0, 16.0)]
        assert abs(np.linalg.norm(two) / np.linalg.norm(one) - factor) < 1e-9
    grad_a, grad_b = lora_gradients(G, rows[:4], np.zeros((16, 4)), 2.0)
    assert not grad_a.any() and np.abs(grad_b).max() > 1e-3
    # Section 3: 64 equal singular values, rank 16 keeps 25 % (not (16/64)^2 = 6.25 %). Alpha does not move the limit:
    # the best adapter for alpha = 8 and alpha = 16 gives the same correction s B A.
    assert abs(kept_share(decaying_spectrum(1.0), 16) - 0.25) < 1e-12 and (16 / 64) ** 2 == 0.0625
    rng = np.random.default_rng(7)
    D = rng.normal(size=(10, 10))
    U, s, Vt = np.linalg.svd(D)
    fits = [(alpha / 3) * ((3 / alpha) * U[:, :3] * s[:3]) @ Vt[:3] for alpha in (8.0, 16.0)]
    assert np.allclose(fits[0], fits[1], atol=1e-12)
    assert abs(1.0 - np.linalg.norm(D - fits[0]) ** 2 / np.linalg.norm(D) ** 2 - kept_share(s, 3)) < 1e-12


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
    _d = service_defaults()
    mo.md(rf"""
    # LoRA: a low-rank correction of frozen weights

    A language model or a vision-language policy can have billions of weights.
    One fine-tuned copy for each task then costs a lot of memory.
    LoRA (low-rank adaptation) freezes the weights and trains a small correction for each task.
    Two numbers control it: the rank $r$ sets what the correction can hold, and $\alpha$ sets how fast it moves.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The post-training lesson that this notebook supports | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | One adapter for each training session on a shared base model: `LocalSession` | [`reinforcement_learning/post_training/local_session.py`](../../reinforcement_learning/post_training/local_session.py) |
    | LoRA on a vision-language policy, with $\alpha = 2r$ for every rank: `LoraConfig` | [`integrations/policy_api/finetune.py`](../../integrations/policy_api/finetune.py) |
    | The singular value decomposition and the best low-rank approximation | [`interactive_math/math_for_robotics/07_svd_low_rank.py`](../math_for_robotics/07_svd_low_rank.py) |
    | The loss that an adapter trains on | [`interactive_math/post_training/01_sft_masked_cross_entropy.py`](01_sft_masked_cross_entropy.py) |

    Sources: Hu et al. (2021), [arXiv 2106.09685](https://arxiv.org/abs/2106.09685), section 4.1,
    and the Together documentation, [LoRA vs. full-weight training](https://docs.together.ai/docs/post-training/lora-vs-full-weight).
    The defaults of the service are $r = {_d["rank"]}$ and $\alpha = {_d["alpha"]}$ ([API reference](https://docs.together.ai/reference/post-training/training-sessions-create), `LoraConfig`).

    | Term | Meaning |
    |:---|:---|
    | Token | A piece of text with an integer id. A language model turns tokens into vectors and multiplies them by weight matrices. |
    | Adapter | The two small matrices $A$ and $B$ of one task. |
    | Trainer | The copy of the model that gets gradients. With LoRA, only the adapter gets them. |
    | Generator | The copy of the model that samples text. It loads the same base weights and the adapter. |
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
    ## 1. Two thin matrices instead of one large one

    A fine-tuned copy of every weight matrix for every task costs a lot of memory.
    Can a few trained numbers change a large frozen matrix instead?
    A layer multiplies its input $x$ by a weight matrix $W$ with $d_{out}$ rows and $d_{in}$ columns.
    A product of a tall thin matrix and a flat thin matrix has the full size of $W$ (T1).
    So LoRA keeps $W$ fixed and adds such a product:

    $$W' = W + \frac{\alpha}{r}\, B A, \qquad A \in \mathbb{R}^{r \times d_{in}}, \quad B \in \mathbb{R}^{d_{out} \times r}.$$

    $A$ reads $r$ numbers from the input, and $B$ writes them into the output. The rank $r$ is the width of this passage (T1).
    $A$ starts at random values and $B$ at zero. So $W' = W$ at the start: training begins exactly at the pretrained model.
    The adapter holds $r\,(d_{in} + d_{out})$ numbers, and the full matrix holds $d_{in}\, d_{out}$.

    The base is frozen, so many adapters can share it.
    The [multi-LoRA page](https://docs.together.ai/docs/post-training/multi-lora) uses this for parameter sweeps: several training sessions run on one set of base weights.
    The cookbook says the same in [`multi_lora.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/multi_lora.py):
    $N$ adapters cost roughly the GPUs of one base model instead of $N$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    _side = {"min_value": 64, "max_value": 8192, "step": 64, "digits": 0, "color": MODEL}
    size_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{adapter} &= r\,(d_{in} + d_{out}) = \note{nr}{\tangle{r}} \cdot (\note{ni}{\tangle{din}} + \note{no}{\tangle{dout}}) \\"
                r"\text{full matrix} &= d_{in} \cdot d_{out}, \qquad N = \note{nn}{\tangle{N}}"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 32, "min_value": 1, "max_value": 256, "step": 1, "digits": 0, "color": STATE},
                "din": {"value": 4096, **_side},
                "dout": {"value": 4096, **_side},
                "N": {"value": 5, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "nr": "rank",
                "ni": "input width",
                "no": "output width",
                "nn": "fine-tuned versions of the matrix",
            },
            theme="light",
        )
    )
    return (size_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, size_widget):
    _v = size_widget.values
    _r, _din, _dout, _N = (int(round(_v[_k])) for _k in ("r", "din", "dout", "N"))
    _gap = 0.06 * max(_din, _dout)
    _span = 1.02 * (max(_din, _dout) + _gap + _r)
    _blocks = [
        {"x1": 0, "x2": _din, "y1": 0, "y2": _dout, "fill": "#d9d9d9", "stroke": "#8a8a8a"},
        {"x1": _din + _gap, "x2": _din + _gap + _r, "y1": 0, "y2": _dout, "fill": "#246bce", "stroke": "#246bce"},
        {"x1": 0, "x2": _din, "y1": _dout + _gap, "y2": _dout + _gap + _r, "fill": "#246bce", "stroke": "#246bce"},
    ]
    _names = [{"x": _din / 2, "y": _dout / 2, "s": "W frozen"}] if min(_din, _dout) >= 0.3 * _span else []
    scale_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 12, marginTop: 40, marginRight: 12,
            style: { fontSize: "12px" },
            x: { domain: [0, span], axis: "top", ticks: 4, tickFormat: d3.format("d"), label: "columns" },
            y: { domain: [span, 0], ticks: 4, tickFormat: d3.format("d"), label: "rows", labelAnchor: "top" },
            marks: [
                Plot.rect(blocks, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "fill", stroke: "stroke", strokeWidth: 1 }),
                Plot.text(names, { x: "x", y: "y", text: "s", fontSize: 14, fill: "#444444" }),
            ],
        })
        """,
        variables={"blocks": _blocks, "names": _names, "span": _span},
        width=370,
        height=370,
    )
    _counts = range(1, 21)
    _rows = []
    for _n in _counts:
        _full, _shared = stored_numbers(_n, _r, _din, _dout)
        _rows += [{"n": _n, "v": _full / 1e6, "plan": "N full copies"}, {"n": _n, "v": _shared / 1e6, "plan": "one base, N adapters"}]
    _now = stored_numbers(_N, _r, _din, _dout)
    memory_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 48, marginTop: 26,
            style: { fontSize: "12px" },
            color: { legend: true, domain: ["N full copies", "one base, N adapters"], range: ["#b45b1b", "#246bce"] },
            x: { domain: [1, 20], label: "fine-tuned versions N", labelOffset: 38 },
            y: { grid: true, zero: true, label: "stored numbers (millions)" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([dots[0].n], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "n", y: "v", stroke: "plan", strokeWidth: 2.5 }),
                Plot.dot(dots, { x: "n", y: "v", fill: "plan", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "dots": [{"n": _N, "v": _now[0] / 1e6, "plan": "N full copies"},
                                            {"n": _N, "v": _now[1] / 1e6, "plan": "one base, N adapters"}]},
        width=440,
        height=340,
    )
    mo.vstack(
        [
            size_widget,
            mo.hstack([scale_plot, memory_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the three matrices at one common scale, which adapts to the widths.
                Gray is the frozen $W$. Blue is the adapter: $B$ on the right, and $A$ below.
                Right: the stored numbers for this one matrix. Orange is full copies, and blue is adapters on a shared base.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, size_widget):
    _v = size_widget.values
    _r, _din, _dout, _N = (int(round(_v[_k])) for _k in ("r", "din", "dout", "N"))
    _small, _full = lora_params(_r, _din, _dout), _din * _dout
    _copies, _shared = stored_numbers(_N, _r, _din, _dout)
    _even = break_even_rank(_din, _dout)
    _note = "The adapter is smaller than the matrix." if _r < _even else "Here the adapter holds no fewer numbers than the matrix itself."
    mo.md(rf"""
    **Analogy.** A printed textbook stays on the shelf. Each reader keeps a thin sheet of corrections for it.
    Many readers can share one book, and nobody prints a new one.

    **Do.** Predict first, then drag to check:

    1. Double the rank from 32 to 64. How does the size of the adapter change?
    2. Halve both widths, from 4096 to 2048. Which shrinks faster, the adapter or the full matrix?
    3. Set both widths to 256, and raise the rank past 128. Does LoRA still save anything?

    **Observe.** The adapter trains ${_small / 1e6:,.3f}$ million numbers, and the full matrix has ${_full / 1e6:,.3f}$ million.
    The share is ${100.0 * _small / _full:.2f}$ %. The sizes are equal at the rank $\frac{{d_{{in}} d_{{out}}}}{{d_{{in}} + d_{{out}}}} = {_even:,.0f}$. {_note}
    For $N = {_N}$ versions, full copies store ${_copies / 1e6:,.2f}$ million numbers. One base with {_N} adapters stores ${_shared / 1e6:,.2f}$ million.
    This is a factor of ${_copies / _shared:.2f}$.

    The count covers the stored weights of one matrix. During training, Adam also keeps two running averages for each trained number.
    So a frozen base saves more memory in training than in storage.
    After training, a merge stores $W + \frac{{\alpha}}{{r}} B A$ as one matrix. The merged layer runs as fast as the original one (Hu et al., section 4.1).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_size = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_size])
    return (check_size,)


@app.cell(hide_code=True)
def _(check_size, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_size.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The scale $\alpha / r$ sets the speed

    Section 1 fixes the size of the adapter. But how fast does the correction move, and what sets that speed?
    Only $A$ and $B$ train, so the loss must pass its gradient through the product $s B A$.
    Write $s = \alpha / r$, and let $G = \partial L / \partial W'$ be the gradient of the loss on the full matrix (T2). The chain rule gives

    $$\frac{\partial L}{\partial A} = s\, B^\top G, \qquad \frac{\partial L}{\partial B} = s\, G A^\top.$$

    At the start $B = 0$, so the gradient of $A$ is zero, and only $B$ moves.
    Plain gradient descent (SGD, T3) with the learning rate $\eta$ gives $\Delta B = -\eta s\, G A^\top$. The weights see this change times $s$ again:

    $$\Delta W' = s\, \Delta B\, A = -\eta\, s^2\, G A^\top A.$$

    Adam divides each entry of the gradient by its own size (T4). Its first step has the size $\eta$ in every entry, whatever $s$ is.
    So only one factor $s$ remains: $\Delta W' \approx -\eta\, s\, \operatorname{sign}(G A^\top)\, A$.
    The service trains LoRA with Adam.
    [The documentation](https://docs.together.ai/docs/post-training/lora-vs-full-weight) says that raising `lora_alpha` alone acts like a higher learning rate.
    The formula shows why: the first Adam step contains the product $\eta\, s$.

    The toy layer has 64 inputs, 64 outputs and one random gradient $G$ with the norm 1.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    _d = service_defaults()
    step_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"s = \alpha / r, \quad \alpha &= \note{na}{\tangle{alpha}}, \quad r = \note{nr}{\tangle{r}}, \quad \eta = \note{ne}{\tangle{eta}} \\"
                r"\text{SGD:}\quad \Delta W' &= -\eta\, s^2\, G A^\top A \\"
                r"\text{Adam:}\quad \Delta W' &\approx -\eta\, s\, \operatorname{sign}(G A^\top)\, A"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": _d["alpha"], "min_value": 1, "max_value": _d["max_alpha"], "step": 1, "digits": 0, "color": WEIGHT},
                "r": {"value": _d["rank"], "min_value": 1, "max_value": 64, "step": 1, "digits": 0, "color": STATE},
                "eta": {"value": 0.010, "min_value": 0.001, "max_value": 0.05, "step": 0.001, "digits": 3, "color": MODEL},
            },
            notes={
                "na": "lora_alpha",
                "nr": "lora_rank: rows of A",
                "ne": "learning rate",
            },
            theme="light",
        )
    )
    return (step_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, step_widget):
    _v, _v0 = step_widget.values, step_widget.committed_values
    _G, _A = toy_layer()
    _rules = {"SGD": first_step_delta, "Adam": first_step_delta_adam}

    def _size(rule, alpha, rank, eta):
        rank = int(round(rank))
        return float(np.linalg.norm(_rules[rule](_G, _A[:rank], eta, alpha / rank)))

    step_numbers = {}
    for _rule in _rules:
        _delta = _rules[_rule](_G, _A[: int(round(_v["r"]))], _v["eta"], _v["alpha"] / _v["r"])
        step_numbers[_rule] = {
            "size": float(np.linalg.norm(_delta)),
            "double": _size(_rule, 2.0 * _v["alpha"], _v["r"], _v["eta"]) / float(np.linalg.norm(_delta)),
            "cosine": cosine(_delta, -_G),
        }
    step_numbers["grad_A"] = float(np.linalg.norm(lora_gradients(_G, _A[: int(round(_v["r"]))], np.zeros((64, int(round(_v["r"])))), _v["alpha"] / _v["r"])[0]))
    _alphas = [1, 2, 4, 8, 16, 32, 64, 128]
    _rows = [{"a": _x, "v": _size(_rule, _x, _v["r"], _v["eta"]), "rule": _rule} for _rule in _rules for _x in _alphas]
    _before = [{"a": _x, "v": _size(_rule, _x, _v0["r"], _v0["eta"]), "rule": _rule} for _rule in _rules for _x in _alphas]
    alpha_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 48, marginTop: 26,
            style: { fontSize: "12px" },
            color: { legend: true, domain: ["SGD", "Adam"], range: ["#b45b1b", "#246bce"] },
            x: { type: "log", base: 2, domain: [1, 128], ticks: [1, 2, 4, 8, 16, 32, 64, 128], tickFormat: d3.format("d"), label: "alpha, at the rank r of the formula", labelOffset: 38 },
            y: { type: "log", domain: [1e-7, 1e3], ticks: [1e-6, 1e-4, 1e-2, 1, 1e2], tickFormat: d => d < 0.01 ? d.toExponential(0) : String(d), grid: true, label: "size of the first step of W'" },
            marks: [
                Plot.ruleX([dots[0].a], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "a", y: "v", z: "rule", stroke: "#999999", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "a", y: "v", stroke: "rule", strokeWidth: 2.5 }),
                Plot.dot(dots, { x: "a", y: "v", fill: "rule", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before,
                   "dots": [{"a": _v["alpha"], "v": step_numbers[_rule]["size"], "rule": _rule} for _rule in _rules]},
        width=430,
        height=340,
    )
    _plans = {"keep alpha": lambda _k: _v["alpha"], "keep alpha / r": lambda _k: _v["alpha"] * _k / _v["r"],
              "keep alpha / sqrt(r)": lambda _k: _v["alpha"] * math.sqrt(_k / _v["r"])}
    _ranks = [1, 2, 4, 8, 16, 32, 64]
    _base = step_numbers["Adam"]["size"]
    _lines = [{"r": _k, "v": _size("Adam", _f(_k), _k, _v["eta"]) / _base, "plan": _name} for _name, _f in _plans.items() for _k in _ranks]
    rank_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 48, marginTop: 26,
            style: { fontSize: "12px" },
            color: { legend: true, domain: ["keep alpha", "keep alpha / r", "keep alpha / sqrt(r)"], range: ["#a23b78", "#246bce", "#777777"] },
            x: { type: "log", base: 2, domain: [1, 64], ticks: [1, 2, 4, 8, 16, 32, 64], tickFormat: d3.format("d"), label: "new rank", labelOffset: 38 },
            y: { type: "log", base: 2, domain: [1 / 16, 16], ticks: [0.125, 0.25, 0.5, 1, 2, 4, 8], tickFormat: d3.format("~g"), grid: true, label: "first Adam step, relative to now" },
            marks: [
                Plot.ruleX([now], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.ruleY([1], { stroke: "#bbbbbb" }),
                Plot.line(lines, { x: "r", y: "v", stroke: "plan", strokeWidth: 2.5, clip: true }),
                Plot.dot([now], { x: d => d, y: 1, fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={"lines": _lines, "now": _v["r"]},
        width=430,
        height=340,
    )
    mo.vstack(
        [
            step_widget,
            mo.hstack([alpha_plot, rank_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the size (Frobenius norm) of the first change of $W'$ against $\alpha$, on two log axes.
                SGD (orange) has the slope 2, and Adam (blue) has the slope 1. Dashed gray shows both lines before the drag.
                Right: the first Adam step after a change of the rank, for three rules for $\alpha$. The black dot is the present setting.
                The gray line bends up near rank 64, because this toy has only 64 inputs.
                """
            ),
        ],
        gap=0.6,
    )
    return (step_numbers,)


@app.cell(hide_code=True)
def _(mo, step_numbers, step_widget):
    _v, _sgd, _adam = step_widget.values, step_numbers["SGD"], step_numbers["Adam"]
    _d = service_defaults()
    _s = _v["alpha"] / _v["r"]
    _up = lambda _power: adam_step_rms(64, 4096, 4096, 1e-4, 64.0**-_power) / adam_step_rms(32, 4096, 4096, 1e-4, 32.0**-_power)
    mo.md(rf"""
    **Analogy.** On a bicycle, $s$ is the gear and $\eta$ is how fast the rider wants to pedal.
    With Adam, the rider pedals at the same speed in every gear, so the distance grows with the gear.
    With SGD, a higher gear also makes the rider pedal faster, so the gear counts twice.

    **Do.** Predict first, then drag to check:

    1. Halve $\alpha$ from 64 to 32. How much does each dot fall?
    2. Set $\alpha$ back to 64, and double $\eta$ to 0.020. Does Adam make a difference between twice $\eta$ and twice $\alpha$?
    3. Raise $r$ from 32 to 64 and keep $\alpha$. What happens to $s$ and to the blue dot?

    **Observe.** The scale is $s = {_s:.3f}$. The first gradient of $A$ has the norm ${step_numbers["grad_A"]:.3f}$, because $B = 0$.
    The first step of $W'$ has the size ${_sgd["size"]:.4g}$ with SGD and ${_adam["size"]:.4g}$ with Adam.
    Twice $\alpha$ multiplies the SGD step by ${_sgd["double"]:.2f}$ and the Adam step by ${_adam["double"]:.2f}$.

    The step reaches only the directions that the rows of $A$ can read.
    The cosine between the SGD step and the full gradient step $-G$ is ${_sgd["cosine"]:.2f}$. For Adam it is ${_adam["cosine"]:.2f}$.
    Both tend to grow with the rank, because more rows can read more directions.

    A higher rank adds random rows, and their steps add up. For $r$ far below $d_{{in}}$, the first Adam step grows like $s \sqrt{{r}}$.
    The table shows a change from rank 32 to 64 on a matrix with 4096 inputs:

    | Rule for $\alpha$ | Scale $s$ | First Adam step | Source |
    |:---|:---|:---|:---|
    | Keep $\alpha$ | falls like $1/r$ | times ${_up(1.0):.2f}$ | Hu et al., section 4.1: set $\alpha$ once and do not tune it |
    | Keep $\alpha / r$ | stays | times ${_up(0.0):.2f}$ | The documentation: raise `lora_alpha` with `lora_rank`, up to {_d["max_alpha"]} |
    | Keep $\alpha / \sqrt{{r}}$ | falls like $1/\sqrt{{r}}$ | times ${_up(0.5):.2f}$ | Kalajdzievski (2023), [arXiv 2312.03732](https://arxiv.org/abs/2312.03732) |

    So a change of the rank usually changes the speed too. After a change of $r$, check the learning rate again.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_speed = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_speed])
    return (check_speed,)


@app.cell(hide_code=True)
def _(check_speed, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_speed.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. What rank $r$ can hold

    Sections 1 and 2 say how large the adapter is and how fast it moves. Neither says whether rank $r$ is enough.
    Full training would change the weights by some matrix $D$. An adapter of rank $r$ can only add matrices of rank $r$ or less (T1).
    How much of $D$ can it copy? Every matrix splits into rank-one terms (T5).
    The singular values $s_1 \ge s_2 \ge \dots$ of $D$ give the answer.
    The best approximation of rank $r$ keeps the $r$ largest of them (Eckart and Young, 1936):

    $$\frac{\|D\|^2 - \min_{A,B} \|D - \tfrac{\alpha}{r} B A\|^2}{\|D\|^2} = \frac{\sum_{i \le r} s_i^2}{\sum_i s_i^2}.$$

    The norm is the Frobenius norm: the root of the sum of all squared entries.
    The scale $\alpha / r$ does not move this limit, because $B$ can take any size. So $r$ sets the capacity, and $s$ sets the speed.

    The toy change $D$ has 64 singular values that fall by a constant factor $\rho$. This shape is an assumption of the toy.
    LoRA rests on the hypothesis that the real $D$ has a low [intrinsic rank](https://arxiv.org/abs/2106.09685) (Hu et al., section 4.1).
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    rank_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{kept} = \frac{\sum_{i \le r} s_i^2}{\sum_{i \le 64} s_i^2}, \qquad"
                r" s_i = \note{nd}{\tangle{rho}}^{\,i-1}, \quad r = \note{nr}{\tangle{r}}"
            ),
            parameters={
                "rho": {"value": 0.90, "min_value": 0.5, "max_value": 1, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "r": {"value": 8, "min_value": 1, "max_value": 64, "step": 1, "digits": 0, "color": STATE},
            },
            notes={"nd": "decay of the singular values", "nr": "rank of the adapter"},
            theme="light",
        )
    )
    return (rank_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rank_widget):
    _v, _v0 = rank_widget.values, rank_widget.committed_values
    _r = int(round(_v["r"]))
    _s = decaying_spectrum(_v["rho"])
    _s0 = decaying_spectrum(_v0["rho"])
    kept_now = kept_share(_s, _r)
    _bars = [{"i": _i + 1, "v": float(_x**2), "part": "kept" if _i < _r else "lost"} for _i, _x in enumerate(_s)]
    spectrum_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 48, marginTop: 26,
            style: { fontSize: "12px" },
            color: { legend: true, domain: ["kept", "lost"], range: ["#246bce", "#b45b1b"] },
            x: { domain: [0.5, 64.5], ticks: [1, 8, 16, 24, 32, 40, 48, 56, 64], label: "index i of the singular value", labelOffset: 38 },
            y: { domain: [0, 1.05], grid: true, label: "squared singular value" },
            marks: [
                Plot.rect(bars, { x1: d => d.i - 0.42, x2: d => d.i + 0.42, y1: 0, y2: "v", fill: "part" }),
                Plot.ruleX([r + 0.5], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "r": _r},
        width=430,
        height=320,
    )
    _curve = [{"r": _k, "v": 100.0 * kept_share(_s, _k)} for _k in range(1, 65)]
    _before = [{"r": _k, "v": 100.0 * kept_share(_s0, _k)} for _k in range(1, 65)]
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 48, marginTop: 26,
            style: { fontSize: "12px" },
            x: { domain: [1, 64], ticks: [1, 8, 16, 24, 32, 40, 48, 56, 64], label: "rank r", labelOffset: 38 },
            y: { domain: [0, 100], grid: true, label: "kept share of the squared norm (%)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(flat, { x: "r", y: "v", stroke: "#bbbbbb", strokeWidth: 1.5 }),
                Plot.line(before, { x: "r", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "r", y: "v", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.ruleX([now], { x: "r", y1: "v", y2: 100, stroke: "#b45b1b", strokeWidth: 4, strokeOpacity: 0.6 }),
                Plot.dot([now], { x: "r", y: "v", fill: "#246bce", r: 5.5 }),
            ],
        })
        """,
        variables={"curve": _curve, "before": _before, "now": {"r": _r, "v": 100.0 * kept_now},
                   "flat": [{"r": _k, "v": 100.0 * kept_share(decaying_spectrum(1.0), _k)} for _k in (1, 64)]},
        width=430,
        height=320,
    )
    mo.vstack(
        [
            rank_widget,
            mo.hstack([spectrum_plot, share_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the squared singular values of the wanted change. Blue bars fit into the adapter, and orange bars do not.
                Right: the kept share against the rank. The orange bar is the part that no adapter of this rank can copy.
                The light gray line is a change without any decay. Dashed gray is the curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (kept_now,)


@app.cell(hide_code=True)
def _(kept_now, mo, rank_widget):
    _v, _t = rank_widget.values, paper_table6()
    _s = decaying_spectrum(_v["rho"])
    _r = int(round(_v["r"]))
    mo.md(rf"""
    **Analogy.** A pianist has $r$ fingers for a piece with 64 notes of different loudness. The best choice is to play the $r$ loudest notes.
    If a few notes carry the melody, a few fingers are enough. If all notes are equally loud, most of the piece is missing.

    **Do.** Predict first, then drag to check:

    1. Set $\rho = 0.70$. How small can $r$ be before the orange bar shows?
    2. Set $\rho = 1.00$. Which share does rank 32 keep now?
    3. Set $\rho = 0.90$ and double $r$ from 8 to 16. Does the lost part halve, or does it shrink faster?

    **Observe.** Rank {_r} keeps ${100.0 * kept_now:.2f}$ % of the squared norm, and ${100.0 * (1.0 - kept_now):.2f}$ % is out of reach.
    At this decay, 90 % needs the rank {rank_for_share(_s, 0.90)}, and 99 % needs the rank {rank_for_share(_s, 0.99)}.

    The share is an upper limit. Training must still find the good directions, and a small error in weights can be a large error in behavior.
    In the LoRA paper, small ranks were often enough. Table 6 gives the accuracy on WikiSQL, with adapters on $W_q$ and $W_v$ and an error of $\pm 0.5$ %.
    It is ${_t[1]:.1f}$ % at rank 1 and ${_t[64]:.1f}$ % at rank 64.
    A footnote in the same section limits this result. The authors do not expect a small $r$ to work for every task, for example for a new language.

    These signs help to read a training log:

    | Sign | Likely cause | What to change |
    |:---|:---|:---|
    | The loss jumps after a change of $\alpha$ alone | With Adam, this is a higher learning rate | Lower $\eta$, or restore $\alpha / r$ |
    | The loss falls more slowly after a change of $r$ alone | The scale $\alpha / r$ fell | Raise $\alpha$ with $r$ |
    | The loss stops above the target, and a higher rank lowers that level | The rank is too small for the task | Raise $r$, then use full-weight training |
    | The gradient norm of $A$ is 0 in step 1 only | $B$ starts at zero | Nothing: this is correct |
    | Both gradient norms stay 0 | $A$ and $B$ both start at zero | Start $A$ at random values |

    The third row follows [the documentation](https://docs.together.ai/docs/post-training/lora-vs-full-weight).
    It advises a higher rank with a higher $\alpha$ first, and full-weight training second.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_capacity = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_capacity])
    return (check_capacity,)


@app.cell(hide_code=True)
def _(check_capacity, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_capacity.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the size of an adapter": mo.md(r"""
            Why count entries? Memory holds every stored number, and Adam keeps extra state for every trained one.
            $A$ has $r\, d_{in}$ entries, and $B$ has $d_{out}\, r$ entries. The sum is $r\,(d_{in} + d_{out})$.
            It equals $d_{in}\, d_{out}$ at $r = \frac{d_{in} d_{out}}{d_{in} + d_{out}}$. For a square matrix this is half the width.

            Why look for wasted numbers? Two different pairs can give the same product, so the count overstates the freedom.
            The adapter holds $r^2$ more numbers than it needs. For any invertible $M$ of size $r \times r$, the pair $(BM,\ M^{-1}A)$ gives the same product $BA$.
            So the product has only $r\,(d_{in} + d_{out}) - r^2$ free directions. At $r = d_{in} = d_{out}$ this is $d_{in}\, d_{out}$, as for a full matrix.

            $N$ versions need $N d_{in} d_{out}$ numbers as full copies, and $d_{in} d_{out} + N r\,(d_{in} + d_{out})$ numbers with a shared base.
            For many versions, the ratio approaches the break-even rank divided by $r$.

            Tests: `test_adapter_size_counts_the_entries`, `test_an_adapter_has_r_squared_redundant_numbers`,
            `test_stored_numbers_match_a_list_of_arrays`, `test_merged_weights_give_the_same_output`.
            """),
            "Derivation: the first step": mo.md(r"""
            Why start from a small change? The gradient is the change of the loss per small change of a weight (T2).
            A small change of the weights changes the loss by $dL = \operatorname{tr}(G^\top dW')$, with $dW' = s\,(dB\, A + B\, dA)$.
            Insert and reorder the trace:

            $$dL = \operatorname{tr}\big((s\, G A^\top)^\top dB\big) + \operatorname{tr}\big((s\, B^\top G)^\top dA\big).$$

            The factors in front of $dB$ and $dA$ are the two gradients. At $B = 0$ the gradient of $A$ is zero, so $A$ does not move in step 1.
            If $A$ were zero too, both gradients would be zero, and the adapter would never learn.

            Why follow one step of $B$? It is the only matrix that moves in step 1.
            SGD (T3) changes $B$ by $-\eta s\, G A^\top$. So $\Delta W' = s\, \Delta B\, A = -\eta s^2\, G A^\top A$.
            One factor $s$ comes from the gradient, and one from the product $s B A$.

            Why does Adam behave differently? It divides by the size of the gradient (T4).
            Adam keeps two running averages, $m$ of the gradient $g$ and $v$ of its square. After the bias correction of step 1, $\hat m = g$ and $\hat v = g^2$.
            The step is $-\eta\, g / (|g| + \epsilon)$: the size $\eta$ with the sign of $g$, as long as $|g|$ is far above $\epsilon = 10^{-8}$.
            The factor $s$ in $g$ cancels, and one factor $s$ remains. Source: Kingma and Ba (2014), [arXiv 1412.6980](https://arxiv.org/abs/1412.6980), Algorithm 1.

            Tests: `test_gradients_match_finite_differences`, `test_sgd_scales_with_s_squared_and_adam_with_s`.
            """),
            "Derivation: in which sense alpha is a learning rate": mo.md(r"""
            Why look beyond the first step? From step 2 on, $A$ moves too, so the first-step rule alone can mislead.
            The first Adam step of $W'$ is proportional to $\eta\, s$. So twice $\alpha$ gives the same first step as twice $\eta$.
            Later steps differ, because $A$ also moves, and a larger $\eta$ moves $A$ faster.

            An exact statement holds for all steps. Multiply $\alpha$ by $c$, and define $\tilde A = \sqrt{c}\, A$ and $\tilde B = \sqrt{c}\, B$.
            Then $c\, s\, B A = s\, \tilde B \tilde A$: the same weights with the old scale $s$.
            Adam with $\epsilon = 0$ ignores the size of the gradient, so $\tilde A$ and $\tilde B$ move with the learning rate $\sqrt{c}\, \eta$.
            So a factor $c$ on $\alpha$ equals a factor $\sqrt{c}$ on both $\eta$ and the start values of $A$.
            For SGD, the learning rate gets the factor $c$ instead of $\sqrt{c}$.

            Hu et al. (section 4.1) say this in words. With Adam, tuning $\alpha$ is roughly the same as tuning the learning rate, if the initialization scales with it.

            `test_alpha_acts_like_a_learning_rate_and_a_start_scale` runs both versions for 40 steps and compares the weights after each step.
            """),
            "Derivation: the first Adam step grows with the root of the rank": mo.md(r"""
            Why does the rank change the step at all? Each row of $A$ adds its own random term to the step.
            Take one output row. Its gradient has the direction $u$ with $\|u\| = 1$, and row $k$ of $A$ is $a_k$ with entries $\mathcal{N}(0, 1/d_{in})$.
            The change of this row of $W'$ is $-\eta s \sum_k \sigma_k a_k$ with the signs $\sigma_k = \operatorname{sign}(u \cdot a_k)$.

            Each term has $\mathbb{E}\|a_k\|^2 = 1$. The mean of one term is $\mathbb{E}[\sigma_k a_k] = \mathbb{E}|u \cdot a_k|\, u = \sqrt{\tfrac{2}{\pi d_{in}}}\; u$.
            Different rows of $A$ are independent, so

            $$\mathbb{E}\Big\|\sum_{k=1}^{r} \sigma_k a_k\Big\|^2 = r + r\,(r-1)\, \frac{2}{\pi\, d_{in}}.$$

            For $r \ll d_{in}$ the first term dominates, and the step has the size $\eta\, s \sqrt{r}$ per output row.
            With a constant $\alpha$ this falls like $1/\sqrt{r}$. With a constant $\alpha / r$ it grows like $\sqrt{r}$.
            Kalajdzievski (2023) studies whole training runs and proves that the factor should be $1/\sqrt{r}$. The first step gives the same rule.

            `test_first_adam_step_grows_with_the_root_of_the_rank` checks the formula against 400 seeded draws of $A$ for each rank.
            """),
            "Derivation: the limit of rank r": mo.md(r"""
            Why the SVD? It splits $D$ into orthogonal rank-one terms (T5), so the squared error splits into a sum.
            Write $D = \sum_i s_i\, u_i v_i^\top$ with orthonormal $u_i$ and $v_i$. The terms are orthogonal, so $\|D\|^2 = \sum_i s_i^2$.
            The Eckart-Young theorem says that the sum of the first $r$ terms is the closest matrix of rank $r$.
            Its squared error is $\sum_{i > r} s_i^2$. [`07_svd_low_rank.py`](../math_for_robotics/07_svd_low_rank.py) gives the proof idea for a plane.

            Why can an adapter reach this limit? Its product has rank $r$ at most (T1), and the best matrix has rank $r$.
            An adapter reaches it: the rows of $A$ are $v_1^\top, \dots, v_r^\top$, and the columns of $B$ are $\frac{r}{\alpha}\, s_i u_i$.
            The factor $\frac{r}{\alpha}$ cancels the scale, so the scale does not change the limit.

            For $s_i = \rho^{\,i-1}$ with $\rho < 1$, the geometric series gives the kept share $\frac{1 - \rho^{2r}}{1 - \rho^{2 \cdot 64}}$.
            While $r$ is far below 64, the lost share shrinks by about the factor $\rho^2$ for each extra rank.
            For $\rho = 1$, the kept share is $r / 64$.

            `test_no_adapter_beats_the_singular_values` fits $A$ and $B$ by alternating least squares from a random start.
            `test_kept_share_of_a_geometric_spectrum` checks the series.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _s, _s_new = _c["alpha"] / _c["rank"], _c["alpha"] / _c["new_rank"]
    _d = _c["size"]
    _size = lora_params(_c["new_rank"], _d, _d) / lora_params(_c["rank"], _d, _d)
    _step = adam_step_rms(_c["new_rank"], _d, _d, 1.0, _s_new) / adam_step_rms(_c["rank"], _d, _d, 1.0, _s)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A run uses $r = {_c["rank"]}$ and $\alpha = {_c["alpha"]}$ on matrices with {_d} inputs and outputs. Its loss stops above the target.
            A colleague sets $r = {_c["new_rank"]}$ and changes nothing else. What happens to the capacity, to the size of the adapter and to the speed?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The adapter can now hold {_c["new_rank"]} singular directions of the wanted change instead of {_c["rank"]}.
                    Its size grows by the factor ${_size:.0f}$, because $r\,(d_{{in}} + d_{{out}})$ is linear in $r$.
                    The scale falls from $s = {_s:.1f}$ to $s = {_s_new:.1f}$. The first Adam step of $W'$ shrinks by the factor ${_step:.2f}$.
                    So the new run is slower at the start, and its early loss can look worse than before.
                    The documentation advises to raise $\alpha$ with $r$, here to {_c["alpha"] * _c["new_rank"] // _c["rank"]}.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the speed did not come, reread section 2 and the derivation of the first step.
            If the capacity did not come, reread section 3 and [`07_svd_low_rank.py`](../math_for_robotics/07_svd_low_rank.py).
            Then read section 4.1 of the [LoRA paper](https://arxiv.org/abs/2106.09685): one page holds the whole method.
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
