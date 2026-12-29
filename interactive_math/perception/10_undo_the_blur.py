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
def sizes():
    """The label (ours): 24 fields of 6 pixels, with 16 pixels of white paper on each side."""
    return {"fields": 24, "width": 6, "margin": 16, "n": 24 * 6 + 2 * 16}


@app.function
def print_label(bits, ink=1.0):
    """Ink of each pixel, 0 for white paper and 1 for black. `bits` holds one label, or one label in each column."""
    s, bits = sizes(), np.asarray(bits, dtype=float)
    x = np.zeros((s["n"], *bits.shape[1:]))
    x[s["margin"] : s["n"] - s["margin"]] = np.repeat(bits, s["width"], axis=0)
    return ink * x


@app.function
def example_bits():
    """The label in the plots."""
    return np.array([int(c) for c in "101100101011010010101101"])


@app.function
def smear_matrix(b):
    """The matrix A of a sideways smear. Each row takes the mean over a window that is b pixels wide."""
    i = np.arange(sizes()["n"])
    return np.clip(b / 2 + 0.5 - np.abs(i[:, None] - i[None, :]), 0.0, 1.0) / b


@app.function
def take_photo(x, b, noise, seed=7):
    """The photo y = A x + noise."""
    return smear_matrix(b) @ x + noise * np.random.default_rng(seed).normal(size=x.shape)


@app.function
def error(x, truth):
    """Typical error of a pixel: the root of the mean square."""
    return float(np.sqrt(np.mean((x - truth) ** 2)))


@app.function
def misread(x, bits):
    """How many fields come out wrong if the mean ink of a field decides between black and white."""
    s = sizes()
    ink = x[s["margin"] : s["n"] - s["margin"]].reshape(s["fields"], s["width"], *x.shape[1:]).mean(axis=1)
    return int(np.sum((ink > 0.5) != (np.asarray(bits) > 0.5)))


@app.function
def data_steps(y, b, count, size=1.0):
    """`count` steps of gradient descent on the misfit |A x - y|^2 / 2. Returns the guess after 0, 1, ... steps."""
    A = smear_matrix(b)
    path = [y]
    for _ in range(count):
        path.append(path[-1] - size * A.T @ (A @ path[-1] - y))
    return path


@app.function
def prior_step(v, push):
    """Pull each pixel toward the nearer end, 0 or 1. A larger `push` pulls harder."""
    return 1.0 / (1.0 + np.exp(-push * (v - 0.5)))


@app.function
def unrolled(y, b, weights):
    """A data step and a prior step in turn, with one pair (step size, push) for each round."""
    A = smear_matrix(b)
    path = [y]
    for size, push in weights:
        path.append(prior_step(path[-1] - size * A.T @ (A @ path[-1] - y), push))
    return path


@app.function
def loss_and_slopes(weights, batches):
    """Mean square error of the unrolled network, and its slope for each weight, by the chain rule."""
    loss, slopes = 0.0, np.zeros_like(weights)
    for truth, y, b in batches:
        A = smear_matrix(b)
        M, c = A.T @ A, A.T @ y
        x, stored = y, []
        for size, push in weights:
            pull = M @ x - c
            v = x - size * pull
            x = prior_step(v, push)
            stored.append((pull, v, x))
        loss += np.mean((x - truth) ** 2) / len(batches)
        back = 2 * (x - truth) / x.size / len(batches)
        for k in range(len(weights) - 1, -1, -1):
            pull, v, out = stored[k]
            inner = back * out * (1 - out)
            slopes[k, 1] += np.sum(inner * (v - 0.5))
            inner = inner * weights[k, 1]
            slopes[k, 0] -= np.sum(inner * pull)
            back = inner - weights[k, 0] * (M @ inner)
    return loss, slopes


@app.function
def training_batch(rng, count=16):
    """Random labels with four smear lengths and 2 % noise: (labels, photos, smear) for each length."""
    out = []
    for b in (5, 8, 11, 14):
        x = print_label(rng.integers(0, 2, (sizes()["fields"], count)))
        out.append((x, smear_matrix(b) @ x + 0.02 * rng.normal(size=x.shape), b))
    return out


@app.function
def train(rounds=5, steps=500, rate=0.1, seed=0):
    """Fit the weights of the unrolled network with the Adam optimizer. Takes a few seconds."""
    rng = np.random.default_rng(seed)
    w = np.tile([1.0, 4.0], (rounds, 1))
    mean, square = np.zeros_like(w), np.zeros_like(w)
    for t in range(1, steps + 1):
        _, g = loss_and_slopes(w, training_batch(rng))
        mean, square = 0.9 * mean + 0.1 * g, 0.999 * square + 0.001 * g * g
        step = rate * 0.5 * (1 + np.cos(np.pi * t / steps))
        w = w - step * (mean / (1 - 0.9**t)) / (np.sqrt(square / (1 - 0.999**t)) + 1e-8)
    return w


@app.function
def trained_weights():
    """The result of train(): (step size, push) for each of the five rounds. test_training_gives_these_weights repeats it."""
    return np.array([[5.99, 4.51], [6.34, 5.21], [1.50, 8.12], [1.19, 8.06], [5.67, 9.45]])


@app.function
def exam(b, count=64, noise=0.02):
    """Labels that the training never saw: (bits, labels, photos)."""
    rng = np.random.default_rng(2026)
    bits = rng.integers(0, 2, (sizes()["fields"], count))
    x = print_label(bits)
    return bits, x, smear_matrix(b) @ x + noise * rng.normal(size=x.shape)


@app.function
def ct_results():
    """PSNR in dB for CT scans of walnuts: (views, cleanup network, unrolled network), both with 3D filters.

    R. Vo and J. Tachella, Efficient Unrolled Networks for Large-Scale 3D Inverse Problems, arXiv 2601.02141, Table 1.
    """
    return [(30, 29.47, 31.17), (50, 32.49, 34.21), (100, 35.22, 37.07)]


@app.function
def error_ratio(db):
    """The factor on the typical error that belongs to a gain in PSNR."""
    return 10 ** (-db / 20)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does a data step do in deblurring?",
         "It blurs the guess, compares it with the photo and corrects the guess: $x \\leftarrow x - \\eta A^\\top(Ax - y)$."),
        ("Why do too many data steps make a noisy photo worse?",
         "The last details to come back are those that the smear made weak. There the noise is stronger than the signal."),
        ("What does the prior step add?",
         "Knowledge about the answer that the photo does not hold, for example that print is black or white."),
        ("What is an unrolled network?",
         "A fixed number of rounds, each with a data step and a prior step. Training sets the weights of all rounds together."),
        ("Your answer looks sharp. How do you test it without the true label?",
         "Blur the answer again and compare it with the photo. The misfit must be as small as the camera noise."),
        ("Why does a small misfit not prove that the answer is right?",
         "A long run of stripes whose period equals the smear turns into even gray. Black first or white first gives the same gray."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A pixel takes a mean",
         "While the shutter is open, a pixel takes the mean of all label pixels that pass it."),
        ("T2", "Downhill on the misfit",
         "The gradient of $\\frac12\\lVert Ax - y\\rVert^2$ is $A^\\top(Ax - y)$. A short step against it lowers the misfit."),
        ("T3", "Print is black or white",
         "The label printer leaves a pixel white or makes it black."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "Data step: explain the photo", ["T1", "T2"]),
        ("U", "Unrolled network: data and prior steps", ["D", "T3"]),
        ("C", "An answer that you can check", ["U"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Five neighbour pixels have the ink 0, 0, 1, 1, 1. What is their mean?",
         "0.6", ["0.5", "1", "3"],
         "The sum is 3, and 3 / 5 = 0.6. A smeared photo consists of such means."),
        ("footing", "The misfit of a guess is f(x) = (2x - 6)² / 2. At x = 1, which way does a downhill step go?",
         "To a larger x", ["To a smaller x", "It stays at x = 1"],
         "The slope is 2 (2x - 6) = -8, so a step against it raises x. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 3."),
        (1, "The photo has noise. You run many more data steps than the best count. What happens to the error?",
         "It grows again", ["It keeps falling", "It stays at its lowest value"],
         "The late steps rebuild the finest stripes. The photo holds little of them, so the steps rebuild noise."),
        (1, "A long black and white pattern repeats every 12 pixels, and the smear is 12 pixels long. What does the photo show?",
         "Even gray", ["The same pattern, softer", "The pattern with the colors swapped"],
         "Each window holds one full period, so each mean is the same. Only the two ends of the pattern leave a trace."),
        (2, "You run only the prior step, five times with a hard push, on a smeared photo. What do you get?",
         "Sharp but wrong bars", ["The true label", "The same gray photo"],
         "The prior step looks at the ink only. It never asks if its answer would give this photo."),
        (2, "The smear gets longer, and you know the new length. What must you change in the unrolled network?",
         "The matrix A", ["All ten weights", "The number of fields", "Nothing at all"],
         "The network holds A as a part. One set of weights serves all smear lengths of the training."),
        (3, "The answer is sharp black and white. Blurred again, it differs from the photo by ten times the noise. What do you do?",
         "Reject the answer", ["Accept it, it is sharp", "Accept it, noise is random"],
         "A true answer leaves only the noise as misfit. This one contradicts the photo."),
        (3, "Two answers have the same small misfit. Are they the same label?",
         "Not always", ["Yes, always", "Only without noise"],
         "A long run of stripes with the period of the smear shows as even gray. Black first or white first gives the same gray."),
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
def test_smear_equals_a_mean_of_moments():
    # Independent path: move the label in 900 small steps, read the ink under each pixel, and average.
    x, b = print_label(example_bits()), 9
    i = np.arange(sizes()["n"])
    moments = (np.arange(900) + 0.5) / 900 * b - b / 2
    seen = np.mean([x[np.clip(np.round(i + m).astype(int), 0, sizes()["n"] - 1)] for m in moments], axis=0)
    assert np.max(np.abs(smear_matrix(b) @ x - seen)) < 1e-9


@app.function
def test_data_steps_follow_the_closed_form():
    # In the singular directions of A, K steps bring back the share 1 - (1 - s^2)^(K + 1) (start: the photo).
    b, count = 9, 40
    y = take_photo(print_label(example_bits()), b, 0.05)
    U, s, Vt = np.linalg.svd(smear_matrix(b))
    share = 1 - (1 - s**2) ** count
    direct = Vt.T @ (share / np.maximum(s, 1e-12) * (U.T @ y) + (1 - s**2) ** count * (Vt @ y))
    assert np.max(np.abs(data_steps(y, b, count)[-1] - direct)) < 1e-9


@app.function
def test_more_steps_help_only_without_noise():
    x = print_label(example_bits())
    for noise, turns in ((0.0, False), (0.05, True)):
        errors = [error(g, x) for g in data_steps(take_photo(x, 12, noise), 12, 300)]
        assert (int(np.argmin(errors)) < 300) == turns


@app.function
def test_stripes_with_the_period_of_the_smear_vanish():
    one, other = print_label([1, 0] * 12), print_label([0, 1] * 12)
    inside = slice(30, 146)
    assert np.max(np.abs((smear_matrix(12) @ one)[inside] - 0.5)) < 1e-12
    assert np.max(np.abs((smear_matrix(12) @ (one - other))[inside])) < 1e-12
    # A long run is hard for the data steps, the short runs of the example label are not.
    long, short = np.array([1, 0] * 12), example_bits()
    wrong = [misread(data_steps(take_photo(print_label(bits), 12, 0.05), 12, 30)[-1], bits) for bits in (long, short)]
    assert wrong[0] >= 5 and wrong[1] == 0


@app.function
def test_slopes_against_small_changes():
    w = np.array([[1.2, 5.0], [2.0, 7.0], [1.0, 4.0]])
    batches = training_batch(np.random.default_rng(3), 4)
    _, slopes = loss_and_slopes(w, batches)
    for i in np.ndindex(*w.shape):
        up, down = w.copy(), w.copy()
        up[i] += 1e-5
        down[i] -= 1e-5
        assert abs((loss_and_slopes(up, batches)[0] - loss_and_slopes(down, batches)[0]) / 2e-5 - slopes[i]) < 1e-9


@app.function
def test_training_gives_these_weights():
    w = train()
    batches = training_batch(np.random.default_rng(50), 64)
    ours, again = loss_and_slopes(trained_weights(), batches)[0], loss_and_slopes(w, batches)[0]
    assert abs(ours / again - 1) < 0.05
    assert ours < loss_and_slopes(np.tile([1.0, 4.0], (5, 1)), batches)[0] / 5


@app.function
def test_the_misfit_finds_a_wrong_answer():
    for ink, passes in ((1.0, True), (0.5, False)):
        x = print_label(example_bits(), ink)
        y = take_photo(x, 9, 0.02)
        u = unrolled(y, 9, trained_weights())[-1]
        assert (error(smear_matrix(9) @ u, y) < 2 * 0.02) == passes
        assert (error(u, x) < 0.05) == passes


@app.function
def test_quiz_answers():
    assert np.mean([0, 0, 1, 1, 1]) == 0.6 and 2 * (2 * 1 - 6) == -8
    # Prior steps alone: nearly all pixels end near 0 or 1, and many fields are wrong. The network reads several smears.
    x, y = print_label(example_bits()), take_photo(print_label(example_bits()), 12, 0.02)
    sure = unrolled(y, 12, [(0.0, 12.0)] * 5)[-1]
    assert np.mean(np.abs(sure - 0.5) > 0.4) > 0.9 and misread(sure, example_bits()) >= 5
    for b in (5, 8, 11):
        assert misread(unrolled(take_photo(x, b, 0.02), b, trained_weights())[-1], example_bits()) == 0


@app.function
def test_error_ratio():
    # PSNR = -20 log10(error / peak), so a gain of 20 dB divides the error by ten.
    assert abs(error_ratio(20) - 0.1) < 1e-12 and abs(-20 * np.log10(error_ratio(1.7)) - 1.7) < 1e-12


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
    # Deblurring: read a label that the motion smeared

    A robot hand swings toward a box and takes a photo of the label. The hand moved, so the stripes melt into gray.
    The robot knows its own speed. So it knows how long the smear is. Can it compute the sharp label?
    This is an inverse problem: we know the result of a process and look for its cause.
    The answer has two parts. One part explains the photo, and the other part knows how labels look.

    | Where this idea lives in the repository | File |
    |---|---|
    | Motion blur as the mean of several renders: the matrix $A$ of this notebook | [`render.py`](../../integrations/cuvslam/render.py), condition `blur` |
    | A network that learns to live with blur, without undoing it | [`keypoint_data.py`](../../integrations/drone_mujoco/perception/keypoint_data.py) |

    Notation: $x$ is the ink of the true label, 0 for white and 1 for black. $y$ is the photo, and $b$ is the smear in pixels.
    $A$ is the matrix that smears, $\eta$ is a step size, and $g$ is the strength of a push.
    The label is ours: 24 fields, each 6 pixels wide, on white paper.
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
    ## 1. Guess, blur the guess, compare

    Each photo pixel is the mean of the label pixels that passed it (T1). All these means together are one equation: $y = Ax$ plus noise.
    Row $i$ of the matrix $A$ holds $1/b$ for each label pixel that passed photo pixel $i$. All other entries are 0.

    Can we divide by $A$? No. Some stripes leave almost no trace in the photo, and a division would blow up the noise there.
    So we walk. Take the photo as the first guess. Blur the guess, compare it with the photo, and correct the guess.
    The gradient tells how (T2). We call this correction the data step.
    Predict before you drag: do 300 steps give a better label than 60?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    walk = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_{k+1} &= x_k - A^\top\left(A\,x_k - y\right),\qquad k = 1,\dots,\note{kk}{\tangle{k}} \\[6pt]"
                r"y &= A\,x + \text{noise},\qquad b = \note{bb}{\tangle{b}},\qquad \text{noise} = \note{ss}{\tangle{s}}\ \%"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 30, "min_value": 0, "max_value": 300, "step": 5, "digits": 0, "color": STATE},
                "b": {"value": 12, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": DATA},
                "s": {"value": 5, "min_value": 0, "max_value": 10, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"kk": "data steps", "bb": "smear, pixels", "ss": "camera noise"},
            theme="light",
        )
    )
    return (walk,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, strips, walk):
    _k, _b, _s = int(walk.values["k"]), walk.values["b"], walk.values["s"] / 100
    _x = print_label(example_bits())
    _path = data_steps(take_photo(_x, _b, _s), _b, 300)
    _errors = [error(g, _x) for g in _path]
    walk_result = {"now": _errors[_k], "best": int(np.argmin(_errors)), "low": min(_errors), "end": _errors[-1],
                   "photo": misread(_path[0], example_bits()), "read": misread(_path[_k], example_bits())}
    walk_strips = strips([("True label", _x), ("Photo", _path[0]), (f"After {_k} steps", _path[_k])], 160)
    walk_curve = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { label: "data steps", domain: [0, 300] }, y: { label: "error of a pixel", grid: true, zero: true },
            marks: [
                Plot.ruleX([best], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "k", y: "e", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(dot, { x: "k", y: "e", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={"curve": [{"k": i, "e": e} for i, e in enumerate(_errors)], "dot": [{"k": _k, "e": _errors[_k]}],
                   "best": walk_result["best"]},
        width=640, height=200,
    )
    mo.vstack(
        [
            walk,
            walk_strips,
            walk_curve,
            mo.md(rf"""
            Blue dot: your guess after {_k} steps. Its error is {walk_result["now"]:.2f}, where black minus white is 1.
            Dashed line: the best count, {walk_result["best"]} steps, with an error of {walk_result["low"]:.2f}. After 300 steps the error is {walk_result["end"]:.2f}.
            The robot calls a field black if its mean ink is above one half. This rule gets {walk_result["photo"]} of 24 fields wrong in the photo, and {walk_result["read"]} in your guess.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _bars = np.array([1, 0] * 12)
    _left = misread(data_steps(take_photo(print_label(_bars), 12, 0.05), 12, 30)[-1], _bars)
    mo.md(rf"""
    **Analogy.** You hear a song through a wall and turn up the treble. The voice gets clear first. Turn further, and you hear hiss.

    **Do.** Predict first, then drag to check:

    1. Set the noise to 0 and drag $k$ to 300. Does the error still fall at the end?
    2. Set the noise to 5, then to 10. Where does the dashed line go?
    3. Keep $b = 12$. Between the pixels 112 and 142, black and white change at each field. What does the photo show there?

    **Observe.** The wide bars come back in the first steps. The fine stripes come back late, since the photo holds little of them.
    Noise has fine stripes too, and the late steps make them stronger. So a noisy photo has a best step count.
    At $b = 12$ the finest stripes, one black and one white field, fit into the smear exactly. The photo is gray there.
    Our label has short runs of them. There the data steps work their way in from the two ends.
    A label with 24 alternating fields is harder: after 30 steps {_left} of its fields are still wrong.
    And every answer stays soft. The robot must add something that it knows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_walk = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_walk])
    return (check_walk,)


@app.cell(hide_code=True)
def _(check_walk, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_walk.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Add what you know about labels

    Print is black or white (T3). Gray must be a mistake. So after each data step we pull each pixel toward the nearer end, 0 or 1.
    This is the prior step: knowledge that we had prior to the photo. The number $g$ sets how hard it pulls.

    A data step and a prior step make one round, and we stop after five rounds. How large are the step $\eta$ and the push $g$ in each round?
    We let data decide. Print random labels, smear them, run all five rounds, and measure the error at the end.
    Then change all ten numbers a little so that the error falls, and repeat. Rounds of a solver, trained as one network: an unrolled network.

    Below you set one pair by hand for all rounds. The trained network has its own pair in each round.
    Predict before you drag: can one pair beat the training?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    rounds = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"v &= x_k - \note{ee}{\tangle{eta}}\; A^\top\left(A\,x_k - y\right) \\[6pt]"
                r"x_{k+1} &= \frac{1}{1 + e^{-g\,(v - 1/2)}},\qquad g = \note{gg}{\tangle{g}},\qquad b = \note{bb}{\tangle{b}}"
                r"\end{aligned}"
            ),
            parameters={
                "eta": {"value": 2.0, "min_value": 0.0, "max_value": 8.0, "step": 0.5, "digits": 1, "color": WEIGHT},
                "g": {"value": 6, "min_value": 2, "max_value": 14, "step": 1, "digits": 0, "color": WEIGHT},
                "b": {"value": 12, "min_value": 3, "max_value": 18, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"ee": "step size", "gg": "push", "bb": "smear, pixels"},
            theme="light",
        )
    )
    return (rounds,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rounds, strips):
    _eta, _g, _b = (rounds.values[k] for k in ("eta", "g", "b"))
    _hand = np.tile([_eta, _g], (5, 1))
    _bits, _x, _y = exam(_b)
    _runs = {"data steps only": data_steps(_y, _b, 5), "your pair": unrolled(_y, _b, _hand), "trained": unrolled(_y, _b, trained_weights())}
    rounds_result = {name: (error(path[-1], _x), misread(path[-1], _bits)) for name, path in _runs.items()}
    _one = print_label(example_bits())
    _photo = take_photo(_one, _b, 0.02)
    rounds_strips = strips([("True label", _one), ("Photo", _photo), ("Prior steps alone", unrolled(_photo, _b, [(0.0, 12.0)] * 5)[-1]),
                            ("Your pair", unrolled(_photo, _b, _hand)[-1]), ("Trained", unrolled(_photo, _b, trained_weights())[-1])], 230)
    rounds_curve = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginRight: 110,
            x: { label: "round", ticks: [0, 1, 2, 3, 4, 5], tickFormat: d => String(d) }, y: { label: "error of a pixel", grid: true, zero: true },
            color: { domain: ["data steps only", "your pair", "trained"], range: ["#147a68", "#a23b78", "#246bce"] },
            marks: [
                Plot.line(curve, { x: "k", y: "e", stroke: "run", strokeWidth: 2 }),
                Plot.text(curve.filter(d => d.k == 5), { x: "k", y: "e", text: "run", fill: "run", dx: 8, textAnchor: "start" }),
            ],
        })
        """,
        variables={"curve": [{"k": i, "e": error(g, _x), "run": name} for name, path in _runs.items() for i, g in enumerate(path)]},
        width=640, height=220,
    )
    _rows = "\n".join(f"            | {name} | {e:.3f} | {wrong} of {_bits.size} |" for name, (e, wrong) in rounds_result.items())
    mo.vstack(
        [
            rounds,
            rounds_strips,
            rounds_curve,
            mo.md(rf"""
            The curves show the mean over 64 new labels with 2 % noise. The training never saw them.

            | After five rounds | Error of a pixel | Fields read wrong |
            |:---|---:|---:|
{_rows}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _show = "\n".join(f"    | {k} | {eta:.2f} | {g:.2f} |" for k, (eta, g) in enumerate(trained_weights(), start=1))

    def _score(weights, b):
        _, x, y = exam(b)
        return error(unrolled(y, b, weights)[-1], x)

    _pair = np.tile([2.5, 12.0], (5, 1))
    _far = exam(14)

    def _wrong(x):
        return misread(x, _far[0])

    mo.md(rf"""
    **Analogy.** You solve a crossword. The clues are the data, and the dictionary is the prior. You go back and forth between them.

    **Do.** Predict first, then drag to check:

    1. Set $\eta = 0$ and $g = 14$. Now only the prior works. Which bars are wrong, and why do they look so sure?
    2. Set $b = 9$, $\eta = 2.5$ and $g = 12$. Who wins, you or the training?
    3. Keep this pair and set $b = 14$. Who wins now?

    **Observe.** At $b = 9$ your pair has an error of {_score(_pair, 9):.3f}, and the trained network has {_score(trained_weights(), 9):.3f}.
    At $b = 14$ it is {_score(_pair, 14):.2f} against {_score(trained_weights(), 14):.2f}. The training saw smears of 5, 8, 11 and 14 pixels and had to serve them all.
    It found weights that no single pair can copy:

    | Round | Step size $\eta$ | Push $g$ |
    |:---:|---:|---:|
{_show}

    The first rounds push softly, and the last one pushes hard. Our reading: a hard push early would fix a mistake for good.
    At $b = 12$ the blue curve even rises in round 2. The training counts the error after the last round only.
    The matrix $A$ sits inside the network. So the same ten numbers work for each smear length that you put in.

    The prior saves rounds, but it is no magic. Take $b = 14$ and count the wrong fields of 1536.
    Five data steps alone leave {_wrong(data_steps(_far[2], 14, 5)[-1])}, and the trained network leaves {_wrong(unrolled(_far[2], 14, trained_weights())[-1])}.
    With 30 data steps, {_wrong(data_steps(_far[2], 14, 30)[-1])} are wrong, although the picture still looks gray and soft.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rounds = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_rounds])
    return (check_rounds,)


@app.cell(hide_code=True)
def _(check_rounds, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_rounds.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Blur the answer again

    The next box has a label in light gray ink. The network never saw gray. It still answers in black and white, and the answer looks perfect.
    A robot has no true label to compare with. But it has the photo, and it knows $A$.
    So blur the answer again. A right answer gives the photo back, up to the camera noise.
    A wrong answer leaves a larger misfit. Our rule: reject an answer if its misfit is above twice the noise.
    Predict before you drag: how pale can the ink get before the rule rejects the answer?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    verify = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{misfit} &= \sqrt{\text{mean of } (A\hat{x} - y)^2}\ \le\ 2\cdot\note{ss}{\tangle{s}}\ \% \\[6pt]"
                r"\text{ink} &= \note{ii}{\tangle{ink}},\qquad b = \note{bb}{\tangle{b}}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 2, "min_value": 1, "max_value": 6, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "ink": {"value": 1.0, "min_value": 0.3, "max_value": 1.0, "step": 0.05, "digits": 2, "color": STATE},
                "b": {"value": 9, "min_value": 3, "max_value": 18, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"ss": "camera noise", "ii": "ink of a dark field", "bb": "smear, pixels"},
            theme="light",
        )
    )
    return (verify,)


@app.cell(hide_code=True)
def _(mo, strips, verify):
    _s, _ink, _b = verify.values["s"] / 100, verify.values["ink"], verify.values["b"]
    _x = print_label(example_bits(), _ink)
    _y = take_photo(_x, _b, _s)
    _A = smear_matrix(_b)
    _net, _walk = unrolled(_y, _b, trained_weights())[-1], data_steps(_y, _b, 30)[-1]
    verify_result = {"net": (error(_A @ _net, _y), error(_net, _x)), "walk": (error(_A @ _walk, _y), error(_walk, _x))}

    def _line(name, pair):
        return f"            | {name} | {pair[0]:.3f} | {'keep' if pair[0] <= 2 * _s else 'reject'} | {pair[1]:.2f} |"

    mo.vstack(
        [
            verify,
            strips([("True label", _x), ("Photo", _y), ("Trained network", _net), ("Its answer, blurred", _A @ _net), ("30 data steps", _walk)], 230),
            mo.md(rf"""
            | Solver | Misfit | Rule: limit {2 * _s:.2f} | True error, hidden from the robot |
            |:---|---:|:---:|---:|
{_line("Trained network", verify_result["net"])}
{_line("30 data steps, no prior", verify_result["walk"])}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _x = print_label(example_bits(), 0.5)
    _y = take_photo(_x, 9, 0.02)
    _net, _walk = unrolled(_y, 9, trained_weights())[-1], data_steps(_y, 9, 30)[-1]
    mo.md(rf"""
    **Analogy.** You add up a long bill in your head. To check it, you take the parts away again and see if zero is left.

    **Do.** Predict first, then drag to check:

    1. Drag the ink from 1 down to 0.5. Which strip tells you first that something is wrong?
    2. At 0.5, compare the true errors of the two solvers. Which one would you trust?
    3. Set the ink back to 1 and raise $b$ to 14. Is the answer right? Does the rule notice?

    **Observe.** At ink 0.5 and $b = 9$ the misfit of the network is {error(smear_matrix(9) @ _net, _y):.2f}, far above the limit of 0.04.
    The plain data steps know nothing about black and white, so gray ink does not harm them. Their error is {error(_walk, _x):.2f}, the network has {error(_net, _x):.2f}.
    A prior helps where it is true, and it invents where it is false.
    The rule works in one direction only. A large misfit proves a wrong answer. A small misfit does not prove a right one.
    A long run of stripes with a period of $b$ pixels is even gray in the photo. Black first or white first: the test cannot tell.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_verify = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_verify])
    return (check_verify,)


@app.cell(hide_code=True)
def _(check_verify, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_verify.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the fine stripes come back late": mo.md(r"""
            What does one data step do to one pattern of stripes? Let the smear shrink the contrast of a pattern by the factor $s$.
            Its error $e$ after a step, without noise, is $e - s\cdot s\,e = (1 - s^2)\,e$. After $K$ steps:

            $$e_K = (1 - s^2)^K\,e_0.$$

            A wide bar has $s$ near 1, and its error is gone after a few steps. A pattern with $s = 0.1$ keeps 99 % of its error in each step.
            Noise in the photo enters the same pattern. If the steps run forever, it grows by the factor $1/s$, here 10.
            For $s = 0$ nothing changes at all. The factors $s$ are the singular values of $A$.
            `test_data_steps_follow_the_closed_form` compares 40 steps with this formula.
            See [the SVD notebook](../math_for_robotics/07_svd_low_rank.py) for singular values.
            """),
            "Derivation: how the training finds the ten numbers": mo.md(r"""
            How does the final error depend on a number in round 1? It passes through all later rounds. The chain rule multiplies their slopes.
            One round is $x_{k+1} = D(x_k - \eta A^\top(Ax_k - y))$, where $D$ is the prior step. So

            $$\frac{\partial x_{k+1}}{\partial x_k} = D'\,(I - \eta A^\top A).$$

            To use this product, the training must keep the values of every round in memory.
            Here that is about 340 kilobytes. For a 3D scan it fills a GPU:
            the notebook [One patch at a time](11_patch_and_fast_operator.py) shows the way out.
            `test_slopes_against_small_changes` moves each number a little and compares the change of the error.
            `test_training_gives_these_weights` runs the whole training again: 500 steps with 64 labels each.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _rows = "\n".join(f"    | {v} | {clean:.2f} dB | {net:.2f} dB | {(1 - error_ratio(net - clean)) * 100:.0f} % |" for v, clean, net in ct_results())
    mo.md(rf"""
    ## 4. On a robot

    A sensor can mix or lose the things that you want to know. If you can write the mixing as a matrix, the two steps stay the same:

    | Sensor | What $A$ does | What the prior knows |
    |:---|:---|:---|
    | Camera on a moving hand | takes the mean along the path | how labels, edges and objects look |
    | Depth camera with holes | drops the pixels without a return | surfaces are smooth between edges |
    | CT scanner for castings and parcels | adds up the material along each X-ray | how the inside of such a part looks |

    How much does the data step give in a large real problem? Romain Vo and Julián Tachella tested it on public X-ray scans of walnuts.
    They kept only a few of the 1200 directions of each scan.
    A cleanup network repairs the first rough picture once. The unrolled network goes back to the measurement in each of its three rounds.
    Both use the same kind of 3D network as prior:

    | X-ray views | Cleanup network | Unrolled network | Less error |
    |---:|---:|---:|---:|
{_rows}

    Source: [Efficient Unrolled Networks for Large-Scale 3D Inverse Problems](https://www.alphaxiv.org/abs/2601.02141), Table 1, eight test walnuts.
    PSNR measures the error on a logarithmic scale. The last column is our conversion.

    Four rules follow for your own robot:

    | Step | Rule |
    |:---|:---|
    | Before all | Take a sharper photo if you can: more light, shorter exposure, slower hand. Lost stripes stay lost. |
    | Build $A$ | Take the smear from the hand speed, the exposure time and the depth. A wrong $A$ gives a wrong answer. |
    | Choose the prior | Train it on what the robot will see, pale ink and dirt included. |
    | Use the answer | Blur it again first. If the misfit is above twice the noise, take a new photo. |

    Our label is one row of pixels, and our prior looks at one pixel at a time. The network of the paper has 96.5 million weights and looks at whole regions.
    We know the smear exactly here. We have not tested this on photos of a real robot.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A colleague shows you a perfect sharp label from a smeared photo. The network is new, and the label was printed on brown cardboard.
            Which one test do you run first? And what does it not tell you?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Blur the sharp label with the known $A$ and compare it with the photo. If the misfit is above the camera noise, the network invented something.
            A small misfit is no proof. Stripes that the smear turned into even gray can still be wrong.
            """)}),
            mo.md(r"""
            **Gap check.** If the test did not come, reread section 3. If the lost stripes surprised you, reread section 1.
            For patterns that vanish when an image shrinks, see [Sampling and interpolation](07_sampling_interpolation.py).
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
