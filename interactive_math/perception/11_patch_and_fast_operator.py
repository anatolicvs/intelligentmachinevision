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
    import numpy as np


@app.function
def print_label(bits, margin=16, width=6):
    """Ink of each pixel, 0 for white paper and 1 for black. `bits` holds one label, or one label in each column."""
    bits = np.asarray(bits, dtype=float)
    paper = np.zeros((margin, *bits.shape[1:]))
    return np.concatenate([paper, np.repeat(bits, width, axis=0), paper])


@app.function
def random_photos(b, count=64, fields=24, noise=0.02, seed=2026):
    """New random labels and their smeared photos: (labels, photos), one label in each column."""
    rng = np.random.default_rng(seed)
    x = print_label(rng.integers(0, 2, (fields, count)))
    return x, smear_matrix(b, len(x)) @ x + noise * rng.normal(size=x.shape)


@app.function
def smear_matrix(b, n):
    """The matrix A of a sideways smear. Each row takes the mean over a window that is b pixels wide."""
    i = np.arange(n)
    return np.clip(b / 2 + 0.5 - np.abs(i[:, None] - i[None, :]), 0.0, 1.0) / b


@app.function
def error(x, truth):
    """Typical error of a pixel: the root of the mean square."""
    return float(np.sqrt(np.mean((x - truth) ** 2)))


@app.function
def trained_weights():
    """(step size, push) for each of five rounds. The notebook 10_undo_the_blur.py trains these ten numbers."""
    return np.array([[5.99, 4.51], [6.34, 5.21], [1.50, 8.12], [1.19, 8.06], [5.67, 9.45]])


@app.function
def unrolled(start, normal, back):
    """The trained network. `normal(x)` gives A^T A x and `back` is A^T y, so the network never needs A itself."""
    x = start
    for size, push in trained_weights():
        x = 1.0 / (1.0 + np.exp(-push * (x - size * (normal(x) - back) - 0.5)))
    return x


@app.function
def solve_whole(y, b):
    """The network on all pixels."""
    A = smear_matrix(b, len(y))
    return unrolled(y, lambda x: A.T @ (A @ x), A.T @ y)


@app.function
def solve_patch(y, b, patch, outside):
    """The network on the pixels `patch` only. `outside` is a guess for all pixels; its values in the patch are not used."""
    A = smear_matrix(b, len(y))
    context = outside.copy()
    context[patch] = 0.0
    rest = y - A @ context
    P = A[:, patch]
    return unrolled(rest[patch], lambda x: P.T @ (P @ x), P.T @ rest)


@app.function
def middle(n, width):
    """The indices of `width` pixels in the middle of n."""
    return np.arange((n - width) // 2, (n - width) // 2 + width)


@app.function
def paper_runs():
    """Training runs of the paper: (name, memory in GB, patch, rounds, batch).

    R. Vo and J. Tachella, arXiv 2601.02141: memory from Tables 1 to 3, patch and rounds from section 4 and the appendix.
    """
    return [("Brain scan, full slices", 75.93, (8, 218, 170), 5, 4), ("Brain scan, patches", 37.02, (8, 128, 128), 5, 4),
            ("Walnut scan, patches", 44.70, (8, 384, 384), 3, 1)]


@app.function
def bytes_per_voxel(run):
    """Memory of a training run for each voxel, round and example of the batch."""
    _, gigabytes, (d, h, w), rounds, batch = run
    return gigabytes * 1e9 / (d * h * w * rounds * batch)


@app.function
def memory_gb(depth, side, rounds):
    """Training memory in GB for one patch of depth x side x side voxels, with the mean rate of paper_runs()."""
    return float(np.mean([bytes_per_voxel(r) for r in paper_runs()])) * depth * side * side * rounds / 1e9


@app.function
def paper_speed():
    """(name, seconds for each step, PSNR in dB) without and with the fast stand-in. Same paper, Table 3, rows with patches."""
    return [("Walnut scan with X-rays", (1.65, 34.11), (1.21, 34.15)), ("Brain scan with MRI", (1.10, 35.85), (1.09, 35.09))]


@app.function
def corner_light(dark, n=96):
    """The light that a lens with dark corners lets through: 1 in the middle, 1 - dark at the edge."""
    return 1 - dark * np.linspace(-1, 1, n) ** 2


@app.function
def dark_corner_matrix(b, dark):
    """The normal operator A^T A of a camera with a smear and dark corners, for 96 pixels."""
    A = corner_light(dark)[:, None] * smear_matrix(b, 96)
    return A.T @ A


@app.function
def corner_photos(b, dark, count=64, noise=0.02):
    """The same camera on random labels of 12 fields: (A, labels, photos)."""
    rng = np.random.default_rng(1)
    x = print_label(rng.integers(0, 2, (12, count)), margin=12)
    A = corner_light(dark)[:, None] * smear_matrix(b, 96)
    return A, x, A @ x + noise * rng.normal(size=x.shape)


@app.function
def diagonals(M):
    """The table T with T[i, d] = M[i, i + d], on a ring. Each diagonal of M becomes a column."""
    i = np.arange(len(M))
    return M[i[:, None], (i[:, None] + i[None, :]) % len(M)]


@app.function
def best_fit(M):
    """The best weight w and filter c, so that M[i, i + d] is close to w[i] c[d]. The SVD of diagonals(M) gives them."""
    U, s, Vt = np.linalg.svd(diagonals(M))
    sign = np.sign(np.sum(U[:, 0]))
    return sign * U[:, 0], sign * s[0] * Vt[0]


@app.function
def filter_only(M):
    """The best filter without a weight: the mean of each diagonal."""
    return np.ones(len(M)), diagonals(M).mean(axis=0)


@app.function
def fit_from_probes(M, count, sweeps=12, seed=0):
    """The same fit from `count` random vectors and their products with M. It never reads an entry of M."""
    n = len(M)
    probes = np.random.default_rng(seed).normal(size=(n, count))
    answers = M @ probes
    shifted = np.stack([np.roll(probes, -d, axis=0) for d in range(n)])     # [shift, pixel, probe]
    w = np.ones(n)
    for _ in range(sweeps):
        D = (w[None, :, None] * shifted).reshape(n, -1)
        c = np.linalg.solve(D @ D.T + 1e-6 * n * np.eye(n), D @ answers.ravel())
        out = np.tensordot(c, shifted, axes=1)
        w = np.sum(out * answers, axis=1) / np.sum(out * out, axis=1)
    return w, c


@app.function
def fast_product(fit, x):
    """w * (filter of x) through the Fourier transform. x holds one vector, or one in each column."""
    w, c = fit
    spectrum = np.conj(np.fft.rfft(c))
    shape = (-1,) + (1,) * (x.ndim - 1)
    return w.reshape(shape) * np.fft.irfft(spectrum.reshape(shape) * np.fft.rfft(x, axis=0), len(c), axis=0)


@app.function
def misfit_share(M, fit):
    """How much of M the fit misses: the size of the difference over the size of M."""
    return float(np.linalg.norm(M - fast_product(fit, np.eye(len(M)))) / np.linalg.norm(M))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How do you solve only one patch when the sensor mixes all pixels?",
         "Subtract from the measurement what the known surroundings add to it: $\\tilde y = y - A S_\\perp^\\top x_{context}$. Then solve for the patch."),
        ("Where does the context come from when no true image exists?",
         "From a first rough solution of the whole image. That pass needs no training, so it needs little memory."),
        ("Why does an unrolled network need so much memory in training, and so little afterwards?",
         "The backward pass needs the stored values of every round. A forward pass can forget them."),
        ("Which matrix repeats in every data step?",
         "The normal operator $A^\\top A$. The other part, $A^\\top y$, is computed once."),
        ("How do you fit a fast stand-in for $A^\\top A$ without any images?",
         "Send random vectors through $A^\\top A$ and fit a weight for each pixel and one filter to the answers."),
        ("When does a fast stand-in not pay?",
         "When the data step is already cheap. In the MRI test of the paper it saved no time and cost quality."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A linear sensor adds up",
         "The photo of two things together is the sum of their photos: $A(x_1 + x_2) = Ax_1 + Ax_2$."),
        ("T2", "Training looks back",
         "The backward pass needs the values inside every round, so training stores them all."),
        ("T3", "Equal shifts, one filter",
         "If each row of a matrix is the row above, moved by one on a ring, the matrix is a filter. "
         "The Fourier transform turns a filter into one multiplication for each frequency."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Patch: subtract the known context", ["T1"]),
        ("M", "Memory follows the patch size", ["P", "T2"]),
        ("F", "Fast stand-in: weight times filter", ["T3"]),
        ("G", "Train large problems on one GPU", ["M", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A pixel is the mean of 9 label pixels. Six of them are known, with the sum 4. The pixel shows 7/9. What is the sum of the other three?",
         "3", ["7", "4", "11"],
         "The nine add up to 7, and 7 - 4 = 3. Section 1 does this for all pixels at once. "
         "If this was new, read [Deblurring](10_undo_the_blur.py), section 1."),
        ("footing", "What does a data step do?",
         "Blur the guess, compare, correct", ["Sharpen the edges of the photo", "Pull each pixel to black or white"],
         "The pull to black or white is the prior step. See [Deblurring](10_undo_the_blur.py), sections 1 and 2."),
        (1, "You cut a patch out of a smeared photo and solve it alone. Where are the errors largest?",
         "At its edges", ["In its middle", "Equal everywhere"],
         "Only pixels within the smear length of the edge hold ink from outside. The middle never sees it."),
        (1, "A CT scanner adds up the material along whole rays. Which part of the surroundings must you subtract for a small patch?",
         "All that its rays cross", ["A thin border around it", "None of it"],
         "Each ray through the patch also crosses the rest of the object. A smear reaches a few pixels, a ray reaches everything."),
        (2, "You halve the side of a square patch and keep its depth. What happens to the training memory?",
         "It falls to a quarter", ["It halves", "It stays the same", "It falls to an eighth"],
         "The memory follows the number of voxels, and the side counts twice."),
        (2, "After the training, the network runs on a scan of 501 x 501 x 501 voxels. Must it store every round?",
         "No, only the current one", ["Yes, all rounds", "Yes, but in half precision"],
         "Only the backward pass needs the old values. Without training there is no backward pass."),
        (3, "You fit the stand-in for a new scanner. Which training images do you need?",
         "None, random vectors do", ["A thousand real scans", "One perfect scan"],
         "The fit copies the operator and not the images. Any input shows what the operator does."),
        (3, "The data step takes 5 % of the time of a round. A stand-in makes it free. How much faster is a round?",
         "About 5 %", ["About 50 %", "Twenty times"],
         "The other 95 % stay. This is why the brain scans gained no time."),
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
def test_a_patch_with_the_true_context_is_exact():
    # Without noise the two sides of the patch equation agree to the last digit.
    x, _ = random_photos(9)
    A, patch = smear_matrix(9, len(x)), middle(len(x), 48)
    context = x.copy()
    context[patch] = 0.0
    assert np.max(np.abs(A[:, patch] @ x[patch] - (A @ x - A @ context))) < 1e-12


@app.function
def test_the_context_matters_only_near_the_edge():
    x, y = random_photos(9)
    patch = middle(len(x), 72)
    gap = np.abs(solve_patch(y, 9, patch, x) - solve_patch(y, 9, patch, np.zeros_like(x))).max(axis=1)
    assert gap[0] > 0.5 and gap[-1] > 0.5 and gap[30:42].max() < 0.02
    rough = solve_patch(y, 9, patch, solve_whole(y, 9))
    assert abs(error(rough, x[patch]) - error(solve_patch(y, 9, patch, x), x[patch])) < 1e-3


@app.function
def test_three_runs_have_the_same_rate():
    rates = [bytes_per_voxel(r) for r in paper_runs()]
    assert 12_000 < min(rates) and max(rates) < 14_500
    assert abs(memory_gb(8, 384, 3) / 44.70 - 1) < 0.06
    assert memory_gb(501, 501, 3) > 4000


@app.function
def test_the_fit_is_the_best_product_of_weight_and_filter():
    # Independent path: the size of what the fit misses against the singular values, and 200 nearby fits.
    M = dark_corner_matrix(9, 0.6)
    w, c = best_fit(M)
    s = np.linalg.svd(diagonals(M), compute_uv=False)
    least = misfit_share(M, (w, c))
    assert abs(least - np.sqrt(1 - s[0] ** 2 / np.sum(s**2))) < 1e-9
    rng = np.random.default_rng(1)
    for _ in range(200):
        assert misfit_share(M, (w + 0.01 * rng.normal(size=len(w)), c + 0.001 * rng.normal(size=len(c)))) > least


@app.function
def test_blur_alone_and_holes_alone_are_exact():
    n, rng = 96, np.random.default_rng(0)
    gap = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    ring = np.clip(5 - np.minimum(gap, n - gap), 0, 1) / 9            # a smear on a ring: no border
    holes = np.diag((rng.random(n) > 0.3) * 1.0)                      # a depth image with 30 % missing pixels
    assert misfit_share(ring.T @ ring, best_fit(ring.T @ ring)) < 1e-6
    assert misfit_share(holes, best_fit(holes)) < 1e-6
    both = (holes @ ring).T @ (holes @ ring)
    assert misfit_share(both, best_fit(both)) > 0.05


@app.function
def test_the_recipe_of_the_paper_finds_the_same_fit():
    # 3000 steps of the Adam optimizer, each with 4 new random vectors, as in the appendix of the paper.
    M = dark_corner_matrix(9, 0.6)
    n, rng = len(M), np.random.default_rng(0)
    p = [np.ones(n), np.fft.rfft(np.eye(n)[0] * np.trace(M) / n)]
    mean, square = [np.zeros_like(q) for q in p], [np.zeros(len(q)) for q in p]
    for t in range(1, 3001):
        f = np.fft.rfft(rng.normal(size=(n, 4)), axis=0)
        out = np.fft.irfft(p[1][:, None] * f, n, axis=0)
        miss = p[0][:, None] * out - M @ np.fft.irfft(f, n, axis=0)
        slopes = [np.sum(miss * out, axis=1) / 2,
                  np.sum(np.conj(f) * np.fft.rfft(p[0][:, None] * miss, axis=0), axis=1) / n]
        for k, g in enumerate(slopes):
            mean[k] = 0.9 * mean[k] + 0.1 * g
            square[k] = 0.999 * square[k] + 0.001 * np.abs(g) ** 2
            p[k] = p[k] - 0.02 * mean[k] / (1 - 0.9**t) / (np.sqrt(square[k] / (1 - 0.999**t)) + 1e-8)
    fit = p[0], np.fft.irfft(np.conj(p[1]), n)
    assert misfit_share(M, best_fit(M)) < misfit_share(M, fit) < 1.25 * misfit_share(M, best_fit(M))
    assert misfit_share(M, fit_from_probes(M, 8)) < 1.25 * misfit_share(M, best_fit(M))


@app.function
def test_a_patch_needs_only_a_short_transform():
    # The patch has 24 of 96 pixels. A transform of twice its length gives the same product as the long one.
    w, c = best_fit(dark_corner_matrix(9, 0.6))
    n, p = 96, 24
    patch, x = middle(n, p), np.random.default_rng(4).normal(size=p)
    long = np.zeros(n)
    long[patch] = x
    short = np.concatenate([c[:p], [0.0], c[n - p + 1 :]])            # shifts 0 to p-1 and -(p-1) to -1
    out = np.fft.irfft(np.conj(np.fft.rfft(short)) * np.fft.rfft(x, 2 * p), 2 * p)[:p]
    assert np.max(np.abs(w[patch] * out - fast_product((w, c), long)[patch])) < 1e-12


@app.function
def test_quiz_answers():
    assert round(9 * 7 / 9) - 4 == 3
    assert memory_gb(8, 192, 3) / memory_gb(8, 384, 3) == 0.25
    assert abs(1 / 0.95 - 1.05) < 0.01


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

    def strips(rows, height=190):
        """The rows (name, ink) as gray strips under each other."""
        return ObservablePlot(
            """
            Plot.plot({
                width, height, marginLeft: 150, marginRight: 10, marginTop: 6,
                x: { domain: [0, n], label: "pixel" },
                y: { domain: [names.length, 0], ticks: names.map((_, i) => i + 0.5), tickFormat: d => names[Math.floor(d)], tickSize: 0, label: null },
                color: { type: "linear", scheme: "greys", domain: [0, 1], clamp: true },
                marks: [
                    Plot.raster(z, { width: n, height: names.length, x1: 0, x2: n, y1: 0, y2: names.length, imageRendering: "pixelated" }),
                    Plot.ruleY(names.map((_, i) => i), { stroke: "white", strokeWidth: 8 }),
                ],
            })
            """,
            variables={"z": [round(float(q), 3) for _, row in rows for q in row], "names": [name for name, _ in rows],
                       "n": len(rows[0][1])},
            width=640, height=height,
        )

    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo, strips


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Large inverse problems: one patch at a time on one GPU

    The [deblurring notebook](10_undo_the_blur.py) trained a small network that reads a smeared label. The network goes back to the photo in each round.
    Now the robot scans a whole part in 3D, with 501 voxels along each side. The same training would need thousands of gigabytes.
    Can we train on a small patch instead? A sensor that mixes everything makes this hard: each measurement also holds what lies outside the patch.
    Two ideas solve it. Subtract what the surroundings add, and replace the slow part of each round by a fast stand-in.

    Romain Vo and Julián Tachella published both ideas in
    [Efficient Unrolled Networks for Large-Scale 3D Inverse Problems](https://www.alphaxiv.org/abs/2601.02141).
    We rebuild them with one row of pixels.

    | Where this idea lives in the repository | File |
    |---|---|
    | A solver that keeps a window of poses and holds the old ones as known | [`window_ba.py`](../../integrations/stereo_vo/numpy_vo/window_ba.py) |
    | Measured training memory of a network | [`integrations/mlsysbook/`](../../integrations/mlsysbook/README.md) |

    Notation: $x$ is the true image and $y$ the measurement. $A$ is the matrix of the sensor, here a smear of $b$ pixels.
    $S$ picks the pixels of the patch, and $S_\perp$ picks all others. $K$ is the number of rounds.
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
    ## 1. Solve a patch, subtract the rest

    Cut a patch out of a smeared photo. The pixels near its edge hold ink from outside. A solver that sees the patch alone must explain this ink with wrong bars.

    The sensor adds up (T1). So the measurement is one part from the patch plus one part from the surroundings, the context.
    If we know the context, we send it through $A$ and subtract the result. What remains belongs to the patch only:

    $$\tilde y = y - A\,S_\perp^\top x_{\text{context}},\qquad \tilde A = A\,S^\top,\qquad \tilde y = \tilde A\,x_{\text{patch}}.$$

    In training the true image is there, so the context is exact. The robot has no true image. It first solves the whole photo roughly and takes the context from there.
    Predict before you drag: how much worse is the rough context than the true one?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    crop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{patch} = \note{pp}{\tangle{p}}\ \text{of}\ 176\ \text{pixels},\qquad b = \note{bb}{\tangle{b}}"
            ),
            parameters={
                "p": {"value": 48, "min_value": 12, "max_value": 144, "step": 12, "digits": 0, "color": MODEL},
                "b": {"value": 9, "min_value": 3, "max_value": 14, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"pp": "patch width", "bb": "smear, pixels"},
            theme="light",
        )
    )
    return (crop,)


@app.cell(hide_code=True)
def _(ObservablePlot, crop, mo, strips):
    _p, _b = int(crop.values["p"]), crop.values["b"]
    _x, _y = random_photos(_b)
    _patch = middle(len(_x), _p)
    _whole = solve_whole(_y, _b)
    _runs = {"ignored": solve_patch(_y, _b, _patch, np.zeros_like(_x)), "rough": solve_patch(_y, _b, _patch, _whole),
             "true": solve_patch(_y, _b, _patch, _x)}
    _names = {"ignored": "Context ignored (taken as white)", "rough": "Context from a rough first pass", "true": "True context"}
    _wrong = {name: error(got, _x[_patch]) for name, got in _runs.items()}
    crop_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginRight: 70,
            x: { label: "pixel of the patch" }, y: { label: "error of the pixel", grid: true, domain: [0, 0.8] },
            color: { domain: ["ignored", "rough", "true"], range: ["#b45b1b", "#147a68", "#246bce"], legend: true },
            marks: [
                Plot.line(rows.filter(d => d.run == "rough"), { x: "i", y: "e", stroke: "run", strokeWidth: 6, strokeOpacity: 0.5, clip: true }),
                Plot.line(rows.filter(d => d.run != "rough"), { x: "i", y: "e", stroke: "run", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"rows": [{"i": i, "e": float(e), "run": name} for name, got in _runs.items()
                            for i, e in enumerate(np.sqrt(np.mean((got - _x[_patch]) ** 2, axis=1)))]},
        width=640, height=240,
    )
    _one = 5
    _rows = "\n".join(f"            | {_names[name]} | {e:.3f} |" for name, e in _wrong.items())
    mo.vstack(
        [
            crop,
            strips([("True patch", _x[_patch, _one]), ("Photo", _y[_patch, _one]), ("Context ignored", _runs["ignored"][:, _one]),
                    ("Rough context", _runs["rough"][:, _one])], 190),
            crop_plot,
            mo.md(rf"""
            The strips show one label, the curves the mean over 64 labels with 2 % noise. Where the first pass is right, blue lies on green.

            | Patch solved with | Error of a pixel |
            |:---|---:|
{_rows}

            The network on the whole photo has an error of {error(_whole[_patch], _x[_patch]):.3f} in the same pixels.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analogy.** You want the price of your meal, and the bill is for the whole table. You know what the others ordered. Subtract it.

    **Do.** Predict first, then drag to check:

    1. Drag $b$ from 3 to 9. How far does the error reach into the patch?
    2. Make the patch as small as it gets. Which curve suffers most?
    3. Set $b = 13$. Now the first pass makes mistakes itself. What happens to the green curve?

    **Observe.** Without the context, most of the error sits within one smear length of the edge. With it, the patch comes out as well as in the whole photo.
    The rough context is nearly as good as the true one as long as the first pass reads the label. The patch inherits its mistakes.
    For a smear, a border of $b$ pixels is enough context. A CT scanner adds up along whole rays, so there the context is the entire object.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_crop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_crop])
    return (check_crop,)


@app.cell(hide_code=True)
def _(check_crop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_crop.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _rows = "\n".join(f"    | {r[0]} | {r[1]:.2f} GB | {' x '.join(map(str, r[2]))} | {r[3]} | {r[4]} | {bytes_per_voxel(r) / 1000:.1f} kB |" for r in paper_runs())
    mo.md(rf"""
    ## 2. The patch size sets the memory

    Why does the patch matter so much? In training, the backward pass needs the values inside every round (T2).
    A network keeps many numbers for each voxel, and it does so $K$ times. So the memory grows with voxels times rounds times examples in the batch.

    We can test this with the numbers of the paper. Divide the memory of each run by this product:

    | Training run | Memory | Patch, voxels | Rounds | Batch | Memory for each voxel, round and example |
    |:---|---:|:---:|---:|---:|---:|
{_rows}

    Two different scanners and three patch sizes give nearly the same rate. The last column is our calculation, not a number of the paper.
    The paper trains with a batch of 4 and may build it in several passes. For the brain runs we assume all 4 in memory.
    So one rate predicts the memory of other patches. Predict before you drag: how many slices of 384 x 384 voxels fit on a GPU with 80 GB?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    budget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\text{memory} \approx 13\ \text{kB}\cdot\note{dd}{\tangle{d}}\cdot\note{ss}{\tangle{s}}^{2}\cdot\note{kk}{\tangle{k}}"
            ),
            parameters={
                "d": {"value": 8, "min_value": 1, "max_value": 501, "step": 1, "digits": 0, "color": STATE},
                "s": {"value": 384, "min_value": 32, "max_value": 512, "step": 32, "digits": 0, "color": STATE},
                "k": {"value": 3, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"dd": "slices", "ss": "side, voxels", "kk": "rounds"},
            theme="light",
        )
    )
    return (budget,)


@app.cell(hide_code=True)
def _(ObservablePlot, budget, mo):
    _d, _s, _k = (int(budget.values[k]) for k in ("d", "s", "k"))
    _need = memory_gb(_d, _s, _k)
    budget_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 60, marginRight: 20,
            x: { label: "side of the patch, voxels", domain: [32, 512] },
            y: { type: "log", label: "training memory, GB", domain: [0.01, 20000], ticks: [0.01, 0.1, 1, 10, 100, 1000, 10000], tickFormat: d => String(d), grid: true },
            marks: [
                Plot.ruleY([80], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
                Plot.text([[36, 80]], { text: ["one GPU: 80 GB"], textAnchor: "start", dy: -8, fill: "#b45b1b" }),
                Plot.line(curve, { x: "s", y: "m", stroke: "#6f5cbd", strokeWidth: 2, clip: true }),
                Plot.dot(dot, { x: "s", y: "m", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={"curve": [{"s": s, "m": memory_gb(_d, s, _k)} for s in range(32, 513, 8)], "dot": [{"s": _s, "m": _need}]},
        width=640, height=240,
    )
    _fit = int(80 / memory_gb(1, _s, _k))
    mo.vstack(
        [
            budget,
            budget_plot,
            mo.md(rf"""
            Blue dot: your patch needs about {_need:,.1f} GB, which is {_need / 80:,.2f} times the memory of the GPU.
            With this side and {_k} rounds, {_fit} slices fit. The whole scan of 501 x 501 x 501 voxels would need {memory_gb(501, 501, _k):,.0f} GB.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analogy.** A climber who must come back the same way leaves a rope on every pitch. A climber who walks down the other side carries one rope.

    **Do.** Predict first, then drag to check:

    1. Halve the side from 384 to 192. How does the memory change?
    2. Keep 384 and raise the slices until the dot crosses the dashed line.
    3. Set the slices to 501 and the side to 512. How many GPUs would the training need?

    **Observe.** The side counts twice, the slices and the rounds count once. The whole scan is far out of reach, a thin slab of it fits.
    After the training nobody looks back. The network can then run round by round and patch by patch over the full scan, with little memory.
    The patch has a price. On the brain scans, patches cut the memory from 75.93 to 37.02 GB. They cost 0.38 dB of PSNR (Table 3 of the paper).
    [Training memory](../mlsys/02_training_memory.py) shows a second way out: store less and compute it again.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_budget = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_budget])
    return (check_budget,)


@app.cell(hide_code=True)
def _(check_budget, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_budget.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A fast stand-in for the slow part

    Look at the data step again: $x - \eta\,(A^\top A\,x - A^\top y)$. The part $A^\top y$ never changes, so we compute it once.
    The part $A^\top A\,x$ returns in every round. It is called the normal operator. For a CT scanner it means: send all rays, then send them all back.
    Even for a small patch, these rays cross the whole volume.

    A pure smear treats each pixel alike. Then $A^\top A$ is one filter, and the Fourier transform applies it fast (T3).
    A lens with dark corners does not treat the pixels alike. The stand-in adds one weight for each pixel:

    $$A^\top A \approx \text{diag}(w)\;F^{-1}\,\text{diag}(\lambda)\,F.$$

    Read it from the right: transform, multiply each frequency by $\lambda$, transform back, multiply each pixel by $w$.
    How do we find $w$ and $\lambda$? Send random vectors through the true $A^\top A$ and fit the answers. No image is needed.
    Predict before you drag: how many random vectors does the fit need for 96 pixels?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    probe = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{light at the edge} &= 1 - \note{vv}{\tangle{v}},\qquad b = \note{bb}{\tangle{b}} \\[6pt]"
                r"\text{random vectors} &= \note{qq}{\tangle{q}}"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 0.6, "min_value": 0.0, "max_value": 0.9, "step": 0.05, "digits": 2, "color": MODEL},
                "q": {"value": 2, "min_value": 1, "max_value": 12, "step": 1, "digits": 0, "color": DATA},
                "b": {"value": 9, "min_value": 3, "max_value": 12, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"vv": "dark corners", "qq": "probes", "bb": "smear, pixels"},
            theme="light",
        )
    )
    return (probe,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, probe, strips):
    _v, _q, _b = probe.values["v"], int(probe.values["q"]), probe.values["b"]
    _M = dark_corner_matrix(_b, _v)
    _mine = f"Weight and filter, {_q} probes"
    _fits = {"Filter only": filter_only(_M), _mine: fit_from_probes(_M, _q), "Best weight and filter": best_fit(_M)}
    _A, _x, _y = corner_photos(_b, _v)
    _start, _back = _y / corner_light(_v, len(_y))[:, None], _A.T @ _y
    _exact = unrolled(_start, lambda q: _M @ q, _back)
    _found = {name: (misfit_share(_M, fit), unrolled(_start, lambda q, fit=fit: fast_product(fit, q), _back)) for name, fit in _fits.items()}
    _darks = [i / 20 for i in range(19)]
    _lines = [{"v": v, "m": misfit_share(M, fit(M)), "run": name} for v in _darks for M in [dark_corner_matrix(_b, v)]
              for name, fit in (("filter only", filter_only), ("weight and filter", best_fit))]
    probe_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginRight: 120,
            x: { label: "how dark the corners are", domain: [0, 0.9] }, y: { label: "share of the operator that the fit misses", domain: [0, 0.6], grid: true },
            color: { domain: ["filter only", "weight and filter"], range: ["#b45b1b", "#6f5cbd"] },
            marks: [
                Plot.line(lines, { x: "v", y: "m", stroke: "run", strokeWidth: 2 }),
                Plot.text(lines.filter(d => d.v == 0.9), { x: "v", y: "m", text: "run", fill: "run", dx: 8, textAnchor: "start" }),
                Plot.dot(dot, { x: "v", y: "m", r: 6, fill: "#147a68", clip: true }),
            ],
        })
        """,
        variables={"lines": _lines, "dot": [{"v": _v, "m": _found[_mine][0]}]},
        width=640, height=240,
    )
    _rows = "\n".join(f"            | {name} | {miss * 100:.0f} % | {error(got, _x):.3f} |" for name, (miss, got) in _found.items())
    mo.vstack(
        [
            probe,
            probe_plot,
            strips([("True label", _x[:, 5]), ("Photo", _y[:, 5]), ("Exact operator", _exact[:, 5]), ("Filter only", _found["Filter only"][1][:, 5]),
                    ("Your probes", _found[_mine][1][:, 5])], 230),
            mo.md(rf"""
            Green dot: the fit from your {_q} random vectors. The table runs the trained network with each stand-in in place of $A^\top A$, on 64 labels.

            | Operator in the network | Missed share | Error of a pixel |
            |:---|---:|---:|
            | Exact $A^\top A$ | 0 % | {error(_exact, _x):.3f} |
{_rows}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analogy.** You learn a new kitchen scale. You do not read its circuit plan. You put a few known weights on it and note what it shows.

    **Do.** Predict first, then drag to check:

    1. Raise the probes from 1 to 6. When does the green dot reach the purple line?
    2. Drag the dark corners to 0. Why is the filter alone good enough now?
    3. Drag them to 0.9. What does the filter alone do to the bars at the edge?

    **Observe.** Each probe gives 96 answers, and the fit has 192 unknown numbers. So one probe is too few, and about four are enough here.
    The fit still misses a few percent: dark corners and smear together are not exactly one weight times one filter.
    Holes alone, as in a depth image, or a smear alone on a ring are exact.
    The network has room for this small error at a short smear. At $b = 12$ it reads clearly worse. Test a stand-in on the final answer, not only on the operator.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_probe = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_probe])
    return (check_probe,)


@app.cell(hide_code=True)
def _(check_probe, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_probe.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why random vectors measure the whole operator": mo.md(r"""
            How can a few random vectors stand for all images? Let $R$ be the difference between $A^\top A$ and the stand-in.
            A standard normal vector $z$ has independent entries with the mean square 1. So all mixed terms vanish in the mean:

            $$E\,\lVert Rz\rVert^2 = \sum_{i}\sum_{j} R_{ij}^2 = \lVert R\rVert_F^2.$$

            The mean error on random vectors is the size of the difference itself. A small value means: the stand-in is good for every image.
            The paper runs 3000 steps of the Adam optimizer with 4 new vectors in each step.
            `test_the_recipe_of_the_paper_finds_the_same_fit` repeats this for our 96 pixels.
            """),
            "Derivation: the best weight and filter come from an SVD": mo.md(r"""
            Is there a best fit, and can we compute it? Write the operator in a new table: $T_{i,d}$ is the entry in row $i$, $d$ places to the right.
            The stand-in has $w_i\,c_d$ in this place, where $c$ is the filter. So we look for the best product of one column and one row:

            $$\min_{w,\,c}\ \sum_{i,d}\left(T_{i,d} - w_i\,c_d\right)^2.$$

            This is the best fit of rank one, and the first singular pair of $T$ solves it. See [the SVD notebook](../math_for_robotics/07_svd_low_rank.py).
            The missed share is $\sqrt{1 - \sigma_1^2/\sum_k\sigma_k^2}$. This view is ours; the paper fits by gradient descent.
            It needs the full table, so it works for 96 pixels and not for a CT scan. The random vectors need no table.
            """),
            "Derivation: a patch needs only a short transform": mo.md(r"""
            Must the filter run over the full image if only a patch is unknown? The patch has $p$ pixels, and all others hold zero.
            So the filter moves ink by at most $p - 1$ places to either side. Cut the filter to these shifts and use a transform of length $2p$.
            The product stays exact, and its cost follows the patch and not the image.
            `test_a_patch_needs_only_a_short_transform` compares both for 24 of 96 pixels.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _rows = "\n".join(f"    | {name} | {t0:.2f} s | {t1:.2f} s | {(1 - t1 / t0) * 100:.0f} % | {p1 - p0:+.2f} dB |" for name, (t0, p0), (t1, p1) in paper_speed())
    mo.md(rf"""
    ## 4. On a robot

    Does the fast stand-in pay? The paper measured it on two scanners, both with patches:

    | Scan | Step with $A^\top A$ | Step with the stand-in | Time saved | Change of PSNR |
    |:---|---:|---:|---:|---:|
{_rows}

    Source: [arXiv 2601.02141](https://www.alphaxiv.org/abs/2601.02141), Table 3. The differences are our calculation.
    The X-ray operator is slow, so the stand-in saves time. The quality stays the same.
    The MRI operator is a Fourier transform already, about 5 % of a round. There the stand-in saves nothing and costs quality.

    So measure before you optimize. This table turns the two ideas into rules:

    | Your problem | Rule |
    |:---|:---|
    | The training does not fit into the memory | Train on patches and subtract the context. Take the largest patch that fits. |
    | A smeared camera image, and only the label matters | Crop the label with a border of one smear length. More context adds nothing. |
    | Rays or waves cross the whole object | Solve the whole object roughly first. Then solve each patch with this context. |
    | The data step takes most of the time | Fit a stand-in from random vectors. Check the final error, not only the fit. |
    | The data step takes a few percent | Leave it alone. |

    Our tests use one row of 96 or 176 pixels and a sensor that we know exactly.
    We have not trained a 3D network here. The memory rate comes from three runs of one network type, and another network has another rate.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A team wants to train on CT scans. Each scan has 256 slices with 384 x 384 voxels. The network has three rounds, and the GPU has 80 GB.
            Does it fit? What do you change, and what do you do with the voxels outside the patch?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            It needs about {memory_gb(256, 384, 3):,.0f} GB, so it does not fit. About {int(80 / memory_gb(1, 384, 3))} slices do.
            Train on slabs of 8 slices, with about {memory_gb(8, 384, 3):.0f} GB. Send the known voxels outside the slab through the scanner model and subtract the result.
            On a new scan, take these voxels from a rough first pass over the whole volume.
            """)}),
            mo.md(r"""
            **Gap check.** If the memory did not come, reread section 2. If the outside voxels puzzled you, reread section 1.
            For the two steps of a round, see [Deblurring](10_undo_the_blur.py).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
